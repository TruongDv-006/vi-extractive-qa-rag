"""Pipeline retriever + extractive reader (E3.8) cho kho ViQuAD và demo.

Task: T2-ALL-03 (TV1 cùng TV2). Đặc tả: docs/modules/05-sinh-cau-tra-loi-va-rag.md §5.5,
schema output docs/03 §3.7.

Luồng cho mỗi câu hỏi:
    retriever.batch_search(câu hỏi, k=top_k)   → hits [{pid, score, rank}]
    corpus[pid]                                 → đoạn văn {pid, text}
    QAPredictor.predict_over_passages(...)      → span tốt nhất (hoặc null nếu mọi đoạn null)
    → một bản ghi 3.7 với mode = "reader".

Khác RAGPipeline của TV3 (sinh bằng LLM): reader chỉ trích span có sẵn trong đoạn, nên không có
prompt, không "bịa" được câu trả lời ngoài ngữ cảnh, và nguồn trích dẫn là chính đoạn chứa span.

Các quyết định thiết kế (giải thích khi vấn đáp):
- `answer = ""` khi từ chối, KHÔNG dùng câu từ chối chuẩn "Không tìm thấy thông tin trong tài
  liệu.". Lý do: `generation.postprocess.parse_output` của TV3 cũng trả `answer = ""` khi LLM từ
  chối, và `evaluation.rag_metrics.evaluate_rag` chấm EM/F1 câu NoAns bằng cách so `answer` với
  gold `""`. Nếu ghi câu từ chối vào `answer` thì EM NoAns sẽ thành 0 dù từ chối đúng. Demo muốn
  hiển thị câu từ chối chuẩn thì dựa vào cờ `abstained`.
- `prompt_version = "none"`: reader không dùng prompt; giá trị này theo cùng quy ước với
  `retriever = "none"` ở chế độ closed-book của TV3, để bảng tổng hợp lọc được.
- `generator = "reader:<reader_name>"` với `reader_name` là exp_id của model QA (vd. "E1.3"),
  đúng ví dụ `"reader:E1.1"` ở docs/03 §3.7.
- `cited_pids = [pid của đoạn chứa span tốt nhất]`, `[]` khi từ chối.
- `raw_output` là "span thô của reader" (docs/03 §3.7). Khi không từ chối thì trùng `answer`.
  Khi từ chối thì là span có điểm cao nhất trên mọi đoạn nếu BỎ QUA ngưỡng null τ, cho biết
  reader "định" trả lời gì; hữu ích để phân tích lỗi từ chối nhầm (false refusal).
- `latency_ms.generate` là thời gian reader đọc top-k đoạn của câu hỏi đó; `retrieve` là thời
  gian truy hồi cả lô chia đều cho số câu trong lô (giống cách TV3 đo).
- Chạy theo lô và ghi dần (append) sau mỗi lô; lần chạy sau bỏ qua qid đã có trong file, nên
  Kaggle/Colab bị ngắt thì chạy lại đúng lệnh cũ là tiếp tục được. Dòng cuối bị ghi dở (do ngắt
  giữa lúc ghi) sẽ được loại bỏ trước khi ghi tiếp.

Module này không import `viqa.retrieval` hay `viqa.common.io` (của TV2) để test chạy được độc
lập: retriever chỉ cần có `search(query, k)` (và tùy chọn `batch_search`) trả về danh sách hit
có thuộc tính hoặc khóa `pid`, `score`, `rank` (như `viqa.retrieval.base.Hit`).
"""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

DEFAULT_PROMPT_VERSION = "none"  # reader không dùng prompt (xem docstring module)


class SupportsSearch(Protocol):
    """Phần giao diện `viqa.retrieval.base.Retriever` mà reader pipeline cần."""

    def search(self, query: str, k: int = 10) -> list[Any]: ...


class SupportsPredictOverPassages(Protocol):
    """Phần giao diện `viqa.qa.predictor.QAPredictor` mà reader pipeline cần."""

    def predict_over_passages(
        self, question: str, passages: list[dict[str, Any]]
    ) -> dict[str, Any]: ...


def hit_to_dict(hit: Any) -> dict[str, Any]:
    """Đổi một hit (dataclass `Hit` của TV2 hoặc dict) về `{"pid", "score", "rank"}`."""
    if isinstance(hit, Mapping):
        pid, score, rank = hit["pid"], hit["score"], hit["rank"]
    else:
        pid, score, rank = hit.pid, hit.score, hit.rank
    return {"pid": str(pid), "score": float(score), "rank": int(rank)}


def load_corpus_map(
    corpus: Mapping[str, Mapping[str, Any]] | Iterable[Mapping[str, Any]] | str | Path,
) -> dict[str, Mapping[str, Any]]:
    """Tạo bảng tra `pid → bản ghi đoạn văn` (schema docs/03 §3.2), giống `RAGPipeline`.

    Nhận dict sẵn có, danh sách bản ghi, hoặc đường dẫn file JSONL của kho.
    """
    if isinstance(corpus, (str, Path)):
        corpus = _read_jsonl_tolerant(Path(corpus))[0]
    if isinstance(corpus, Mapping):
        return dict(corpus)
    return {str(r["pid"]): r for r in corpus if "pid" in r}


def _read_jsonl_tolerant(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Đọc JSONL, bỏ qua dòng hỏng (thường là dòng cuối ghi dở khi phiên bị ngắt).

    Trả `(records, n_bad_lines)`.
    """
    records: list[dict[str, Any]] = []
    n_bad = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            if isinstance(record, dict):
                records.append(record)
            else:
                n_bad += 1
    return records, n_bad


def _write_jsonl(records: Iterable[Mapping[str, Any]], path: Path, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class ReaderPipeline:
    """Truy hồi top-k đoạn rồi dùng extractive reader (`QAPredictor`) để trích câu trả lời."""

    def __init__(
        self,
        retriever: SupportsSearch,
        qa_predictor: SupportsPredictOverPassages,
        corpus: Mapping[str, Mapping[str, Any]] | Iterable[Mapping[str, Any]] | str | Path,
        top_k: int = 5,
        reader_name: str = "reader",
        retriever_name: str | None = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
    ) -> None:
        """
        Args:
            retriever: Retriever của TV2 (hoặc giả lập) có `search(query, k)`.
            qa_predictor: `QAPredictor` đã nạp checkpoint và ngưỡng τ.
            corpus: Kho đoạn văn để lấy `text` theo `pid` (dict, list hoặc đường dẫn JSONL).
            top_k: Số đoạn đưa cho reader.
            reader_name: exp_id của model QA (vd. "E1.3"); ghi thành `generator = "reader:E1.3"`.
            retriever_name: Tên retriever ghi vào output; mặc định là tên lớp.
            prompt_version: Mặc định "none" vì reader không có prompt.
        """
        if top_k <= 0:
            raise ValueError("top_k phải dương")
        self.retriever = retriever
        self.qa_predictor = qa_predictor
        self.corpus_map = load_corpus_map(corpus)
        self.top_k = top_k
        self.generator_name = f"reader:{reader_name}"
        self.retriever_name = retriever_name or type(retriever).__name__
        self.prompt_version = prompt_version

    # ------------------------------------------------------------ từng bước
    def _retrieve_batch(self, questions: list[str]) -> tuple[list[list[dict[str, Any]]], float]:
        """Truy hồi cho cả lô; trả (hits mỗi câu, tổng thời gian ms)."""
        t0 = time.perf_counter()
        batch_search = getattr(self.retriever, "batch_search", None)
        if callable(batch_search):
            raw = batch_search(questions, k=self.top_k)
        else:
            raw = [self.retriever.search(q, k=self.top_k) for q in questions]
        elapsed = (time.perf_counter() - t0) * 1000.0
        # Cắt thêm một lần cho chắc: một số retriever có thể trả nhiều hơn k.
        return [[hit_to_dict(h) for h in hits][: self.top_k] for hits in raw], elapsed

    def get_passage(self, pid: str) -> dict[str, Any]:
        """Lấy đoạn văn theo pid; pid không có trong kho thì trả text rỗng và cảnh báo."""
        passage = self.corpus_map.get(pid)
        if passage is None:
            warnings.warn(f"pid {pid!r} không có trong corpus; dùng text rỗng.", stacklevel=2)
            return {"pid": pid, "title": "", "text": ""}
        return {**passage, "pid": pid}

    def _read(self, qid: str, question: str, hits: list[dict[str, Any]],
              retrieve_ms: float) -> dict[str, Any]:
        """Chạy reader trên các đoạn đã truy hồi và đóng gói bản ghi docs/03 §3.7."""
        passages = [self.get_passage(h["pid"]) for h in hits]
        t0 = time.perf_counter()
        if passages:
            pred = self.qa_predictor.predict_over_passages(question, passages)
        else:  # retriever không trả gì → từ chối
            pred = {"text": "", "is_null": True, "pid": None, "per_passage": []}
        generate_ms = (time.perf_counter() - t0) * 1000.0

        abstained = bool(pred.get("is_null")) or not pred.get("text")
        return {
            "qid": qid,
            "question": question,
            "answer": "" if abstained else pred["text"],
            "abstained": abstained,
            "cited_pids": [] if abstained else [pred["pid"]],
            "retrieved": hits,
            "mode": "reader",
            "retriever": self.retriever_name,
            "generator": self.generator_name,
            "prompt_version": self.prompt_version,
            "top_k": self.top_k,
            "raw_output": _best_raw_span(pred),
            "latency_ms": {"retrieve": round(retrieve_ms, 2), "generate": round(generate_ms, 2)},
        }

    # ------------------------------------------------------------ API
    def answer(self, question: str, qid: str = "") -> dict[str, Any]:
        """Trả lời một câu hỏi (dùng cho demo), trả bản ghi docs/03 §3.7."""
        [hits], retrieve_ms = self._retrieve_batch([question])
        return self._read(qid, question, hits, retrieve_ms)

    def run(
        self,
        questions: list[Mapping[str, Any]],
        out_path: str | Path,
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        """Chạy trên danh sách câu hỏi (`{"qid", "question"}`), ghi dần JSONL, chạy tiếp được.

        Mỗi lô `batch_size` câu: truy hồi cả lô → đọc từng câu → append vào `out_path`. Nếu file
        đã có, các qid đã xong được giữ nguyên và bỏ qua. Trả toàn bộ bản ghi (cũ + mới) theo
        thứ tự trong file.
        """
        if batch_size <= 0:
            raise ValueError("batch_size phải dương")
        path = Path(out_path)
        results: list[dict[str, Any]] = []
        if path.exists():
            results, n_bad = _read_jsonl_tolerant(path)
            if n_bad:  # ghi lại file sạch để dòng hỏng không nằm giữa file sau khi append
                warnings.warn(f"Bỏ {n_bad} dòng hỏng trong {path} (phiên trước bị ngắt).",
                              stacklevel=2)
                _write_jsonl(results, path, mode="w")
        done = {str(r.get("qid")) for r in results}
        remaining = [q for q in questions if str(q["qid"]) not in done]
        print(f"[ReaderPipeline] Đã có {len(done)} câu trong {path}; còn {len(remaining)} câu.")

        for start in range(0, len(remaining), batch_size):
            batch = remaining[start : start + batch_size]
            hits_batch, total_ms = self._retrieve_batch([q["question"] for q in batch])
            per_question_ms = total_ms / len(batch)
            records = [
                self._read(str(q["qid"]), q["question"], hits, per_question_ms)
                for q, hits in zip(batch, hits_batch, strict=True)
            ]
            _write_jsonl(records, path, mode="a")
            results.extend(records)
            print(f"[ReaderPipeline] {min(start + batch_size, len(remaining))}/{len(remaining)}")
        return results


def _best_raw_span(pred: Mapping[str, Any]) -> str:
    """`text` nếu reader trả lời; nếu từ chối thì span điểm cao nhất khi bỏ qua τ."""
    if pred.get("text"):
        return str(pred["text"])
    best_text, best_score = "", float("-inf")
    for passage_pred in pred.get("per_passage") or []:
        for cand in passage_pred.get("candidates") or []:
            if cand.get("text") and cand["score"] > best_score:
                best_text, best_score = cand["text"], cand["score"]
    return best_text
