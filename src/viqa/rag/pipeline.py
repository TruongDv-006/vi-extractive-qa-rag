"""Pipeline RAG end-to-end cho tiếng Việt (ViQA-RAG).

Theo đặc tả docs/modules/05-sinh-cau-tra-loi-va-rag.md §5.4 và docs/03 §3.7:
- Hỗ trợ 3 chế độ: closed_book, rag, oracle.
- Xử lý theo lô (batch_size) để tối ưu throughput GPU.
- Khả năng chạy tiếp được (resumable) khi Kaggle/Colab bị ngắt phiên.
- Xuất dữ liệu đúng chuẩn schema JSONL quy định tại docs/03 §3.7.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from viqa.common.io import append_jsonl, read_jsonl
from viqa.generation.postprocess import parse_output
from viqa.generation.prompts import build_prompt
from viqa.retrieval.base import Retriever


class RAGPipeline:
    """Pipeline RAG tích hợp retriever và mô hình ngôn ngữ lớn (LLM)."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        generator: Any | None = None,
        prompt_version: str = "v1",
        top_k: int = 5,
        mode: str = "rag",
        corpus: dict[str, dict[str, Any]] | list[dict[str, Any]] | str | Path | None = None,
        retriever_name: str | None = None,
        generator_name: str | None = None,
        adapter: str | None = None,
    ) -> None:
        """Khởi tạo RAGPipeline.

        Args:
            retriever: Đối tượng truy hồi (Retriever). Cần thiết khi mode='rag'.
            generator: Đối tượng sinh câu trả lời (LLMGenerator hoặc mock).
            prompt_version: Phiên bản prompt ('v0', 'v1'). Mặc định 'v1'.
            top_k: Số lượng đoạn văn bản cần truy hồi. Mặc định 5.
            mode: Chế độ chạy: 'closed_book', 'rag', hoặc 'oracle'.
            corpus: Kho ngữ cảnh (dict, list hoặc đường dẫn file jsonl) để map pid sang text.
            retriever_name: Tên mô hình truy hồi để ghi vào metadata.
            generator_name: Tên mô hình sinh để ghi vào metadata.
            adapter: Đường dẫn hoặc id của LoRA adapter (nếu có).
        """
        if mode not in ("closed_book", "rag", "oracle"):
            raise ValueError(f"Chế độ '{mode}' không hợp lệ. Chọn trong: closed_book, rag, oracle.")

        if mode == "rag" and retriever is None:
            raise ValueError("Chế độ 'rag' yêu cầu phải cung cấp đối tượng retriever.")

        self.retriever = retriever
        self.generator = generator
        self.prompt_version = prompt_version
        self.top_k = top_k
        self.mode = mode
        self.retriever_name = retriever_name
        self.generator_name = generator_name
        self.adapter = adapter

        # Nạp corpus vào dictionary để tra cứu nội dung đoạn theo pid
        self.corpus_map: dict[str, dict[str, Any]] = {}
        if corpus is not None:
            if isinstance(corpus, (str, Path)):
                records = read_jsonl(corpus)
                self.corpus_map = {r["pid"]: r for r in records if "pid" in r}
            elif isinstance(corpus, list):
                self.corpus_map = {
                    r["pid"]: r for r in corpus if isinstance(r, dict) and "pid" in r
                }
            elif isinstance(corpus, dict):
                self.corpus_map = corpus

    def _get_retriever_name(self) -> str:
        if self.retriever_name:
            return self.retriever_name
        if self.mode == "closed_book":
            return "none"
        if self.mode == "oracle":
            return "oracle"
        if self.retriever is not None:
            return self.retriever.__class__.__name__
        return "none"

    def _get_generator_name(self) -> str:
        if self.generator_name:
            return self.generator_name
        if hasattr(self.generator, "model_id"):
            return str(self.generator.model_id)
        if self.generator is not None:
            return self.generator.__class__.__name__
        return "unknown"

    def get_passage(self, pid: str) -> dict[str, Any]:
        """Lấy thông tin passage theo pid từ corpus_map."""
        if pid in self.corpus_map:
            return self.corpus_map[pid]
        return {"pid": pid, "title": "", "text": ""}

    def answer(
        self,
        question: str,
        qid: str = "",
        gold_pids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Trả lời một câu hỏi đơn lẻ theo đúng quy chuẩn schema docs/03 §3.7."""
        # 1. Truy hồi đoạn tài liệu
        time_retrieve_ms = 0.0
        retrieved_hits: list[dict[str, Any]] = []
        passages: list[dict[str, Any]] | None = None

        if self.mode == "closed_book":
            passages = None
            retrieved_hits = []
        elif self.mode == "oracle":
            pids = gold_pids or []
            passages = [self.get_passage(pid) for pid in pids]
            retrieved_hits = [
                {"pid": pid, "score": 1.0, "rank": idx} for idx, pid in enumerate(pids, start=1)
            ]
        elif self.mode == "rag":
            assert self.retriever is not None
            t0 = time.perf_counter()
            hits = self.retriever.search(question, k=self.top_k)
            time_retrieve_ms = (time.perf_counter() - t0) * 1000.0

            retrieved_hits = [
                {"pid": h.pid, "score": float(h.score), "rank": int(h.rank)} for h in hits
            ]
            passages = [self.get_passage(h.pid) for h in hits]

        # 2. Xây dựng prompt
        few_shot = self.prompt_version != "v0"
        messages = build_prompt(
            question=question,
            passages=passages,
            version=self.prompt_version,
            mode=self.mode,
            few_shot=few_shot,
        )

        # 3. Sinh câu trả lời qua LLM
        assert self.generator is not None, "Chưa cung cấp generator để sinh câu trả lời."
        gen_outputs = self.generator.generate([messages])
        gen_res = gen_outputs[0] if gen_outputs else {"text": "", "n_in": 0, "n_out": 0, "ms": 0.0}

        raw_output = gen_res.get("text", "")
        n_in = gen_res.get("n_in", 0)
        n_out = gen_res.get("n_out", 0)
        time_generate_ms = gen_res.get("ms", 0.0)

        # 4. Hậu xử lý kết quả
        parsed = parse_output(raw_output, passages)

        return {
            "qid": qid,
            "question": question,
            "answer": parsed["answer"],
            "abstained": parsed["abstained"],
            "cited_pids": parsed["cited_pids"],
            "retrieved": retrieved_hits,
            "mode": self.mode,
            "retriever": self._get_retriever_name(),
            "generator": self._get_generator_name(),
            "adapter": self.adapter,
            "prompt_version": self.prompt_version,
            "top_k": self.top_k,
            "raw_output": raw_output,
            "latency_ms": {
                "retrieve": round(time_retrieve_ms, 2),
                "generate": round(time_generate_ms, 2),
            },
            "n_input_tokens": n_in,
            "n_output_tokens": n_out,
        }

    def run(
        self,
        questions: list[dict[str, Any]],
        out_path: str | Path,
        batch_size: int = 8,
        qrels: dict[str, list[str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Chạy pipeline trên danh sách câu hỏi theo lô, có cơ chế resume tự động.

        Args:
            questions: Danh sách câu hỏi, mỗi phần tử tối thiểu có 'qid' và 'question'.
            out_path: Đường dẫn file JSONL lưu kết quả.
            batch_size: Kích thước lô xử lý khi gọi mô hình.
            qrels: Bản đồ {qid: list[gold_pids]} bắt buộc dùng khi mode='oracle'.

        Returns:
            Toàn bộ danh sách kết quả dự đoán theo schema docs/03 §3.7.
        """
        target_path = Path(out_path)
        all_results: list[dict[str, Any]] = []
        done_qids: set[str] = set()

        # Kiểm tra file đã có để phục hồi (resume)
        if target_path.exists():
            existing = read_jsonl(target_path)
            for r in existing:
                if "qid" in r:
                    done_qids.add(r["qid"])
                    all_results.append(r)
            print(
                f"[RAGPipeline] Đã tìm thấy {len(done_qids)} câu hỏi đã hoàn thành trong {target_path}. "  # noqa: E501 (giu nguyen chuoi prompt/log)
                f"Sẽ tiếp tục xử lý các câu còn lại..."
            )

        # Lọc các câu hỏi chưa xử lý
        remaining_questions = [q for q in questions if q.get("qid") not in done_qids]
        total_remaining = len(remaining_questions)

        if total_remaining == 0:
            print("[RAGPipeline] Toàn bộ câu hỏi đã được xử lý xong từ trước.")
            return all_results

        print(
            f"[RAGPipeline] Bắt đầu chạy {total_remaining} câu hỏi (batch_size={batch_size}, mode={self.mode})..."  # noqa: E501 (giu nguyen chuoi prompt/log)
        )

        few_shot = self.prompt_version != "v0"

        for start_idx in range(0, total_remaining, batch_size):
            batch = remaining_questions[start_idx : start_idx + batch_size]
            batch_passages: list[list[dict[str, Any]] | None] = []
            batch_retrieved: list[list[dict[str, Any]]] = []
            batch_retrieve_ms: list[float] = []

            # 1. Truy hồi cho cả batch
            if self.mode == "closed_book":
                for _ in batch:
                    batch_passages.append(None)
                    batch_retrieved.append([])
                    batch_retrieve_ms.append(0.0)

            elif self.mode == "oracle":
                for q in batch:
                    qid = q.get("qid", "")
                    pids = (
                        (qrels.get(qid) if qrels else None)
                        or q.get("gold_pids")
                        or q.get("pids")
                        or ([q["pid"]] if "pid" in q else [])
                    )
                    p_list = [self.get_passage(pid) for pid in pids]
                    r_hits = [
                        {"pid": pid, "score": 1.0, "rank": idx}
                        for idx, pid in enumerate(pids, start=1)
                    ]
                    batch_passages.append(p_list)
                    batch_retrieved.append(r_hits)
                    batch_retrieve_ms.append(0.0)

            elif self.mode == "rag":
                assert self.retriever is not None
                queries = [q["question"] for q in batch]
                t0 = time.perf_counter()
                hits_list = self.retriever.batch_search(queries, k=self.top_k)
                total_ret_ms = (time.perf_counter() - t0) * 1000.0
                avg_ret_ms = total_ret_ms / len(batch) if batch else 0.0

                for hits in hits_list:
                    r_hits = [
                        {"pid": h.pid, "score": float(h.score), "rank": int(h.rank)} for h in hits
                    ]
                    p_list = [self.get_passage(h.pid) for h in hits]
                    batch_passages.append(p_list)
                    batch_retrieved.append(r_hits)
                    batch_retrieve_ms.append(avg_ret_ms)

            # 2. Xây dựng batch prompt
            batch_messages: list[list[dict[str, str]]] = []
            for q_item, passages in zip(batch, batch_passages, strict=False):
                msgs = build_prompt(
                    question=q_item["question"],
                    passages=passages,
                    version=self.prompt_version,
                    mode=self.mode,
                    few_shot=few_shot,
                )
                batch_messages.append(msgs)

            # 3. Sinh câu trả lời hàng loạt
            assert self.generator is not None
            gen_outputs = self.generator.generate(batch_messages)

            # 4. Hậu xử lý và đóng gói bản ghi
            batch_records: list[dict[str, Any]] = []
            for i, q_item in enumerate(batch):
                gen_res = (
                    gen_outputs[i]
                    if i < len(gen_outputs)
                    else {"text": "", "n_in": 0, "n_out": 0, "ms": 0.0}
                )
                raw_text = gen_res.get("text", "")
                n_in = gen_res.get("n_in", 0)
                n_out = gen_res.get("n_out", 0)
                gen_ms = gen_res.get("ms", 0.0)

                passages = batch_passages[i]
                parsed = parse_output(raw_text, passages)

                record = {
                    "qid": q_item.get("qid", ""),
                    "question": q_item["question"],
                    "answer": parsed["answer"],
                    "abstained": parsed["abstained"],
                    "cited_pids": parsed["cited_pids"],
                    "retrieved": batch_retrieved[i],
                    "mode": self.mode,
                    "retriever": self._get_retriever_name(),
                    "generator": self._get_generator_name(),
                    "adapter": self.adapter,
                    "prompt_version": self.prompt_version,
                    "top_k": self.top_k,
                    "raw_output": raw_text,
                    "latency_ms": {
                        "retrieve": round(batch_retrieve_ms[i], 2),
                        "generate": round(gen_ms, 2),
                    },
                    "n_input_tokens": n_in,
                    "n_output_tokens": n_out,
                }
                batch_records.append(record)

            # 5. Ghi ngay đĩa để bảo toàn dữ liệu khi có ngắt đột ngột
            append_jsonl(batch_records, target_path)
            all_results.extend(batch_records)

            len(done_qids) + len(all_results) - len(done_qids)
            print(
                f"[RAGPipeline] Đã xử lý {min(start_idx + batch_size, total_remaining)}/{total_remaining} "  # noqa: E501 (giu nguyen chuoi prompt/log)
                f"(Tổng lưu file: {len(all_results)} câu)"
            )

        print(f"[RAGPipeline] Hoàn thành toàn bộ! Kết quả được ghi tại: {target_path}")
        return all_results
