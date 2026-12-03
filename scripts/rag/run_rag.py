"""Chạy pipeline RAG (hoặc Closed-book, Oracle) trên tập dữ liệu câu hỏi.

Theo đặc tả docs/modules/05-sinh-cau-tra-loi-va-rag.md §5.6 và §7.
Hỗ trợ:
- Cờ --make-subset <N> để tạo tập test1000 phân tầng (seed 42).
- Tự động nạp cấu hình YAML và áp dụng các khóa ghi đè qua --set.
- Chạy tiếp tự động (resumable) nếu bị ngắt quãng giữa chừng.
- Lưu trữ kết quả đúng chuẩn docs/03 §3.7 tại outputs/rag/<exp_id>/<split>.jsonl.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

# Đảm bảo import được module viqa từ src
_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from viqa.common.config import load_config, save_config  # noqa: E402 (bootstrap sys.path cho CLI)
from viqa.common.io import read_jsonl  # noqa: E402 (bootstrap sys.path cho CLI)
from viqa.generation.llm import LLMGenerator  # noqa: E402 (bootstrap sys.path cho CLI)
from viqa.rag.pipeline import RAGPipeline  # noqa: E402 (bootstrap sys.path cho CLI)
from viqa.retrieval.factory import build_retriever  # noqa: E402 (bootstrap sys.path cho CLI)


def make_stratified_subset(
    input_file: Path | str,
    output_file: Path | str,
    n_samples: int = 1000,
    seed: int = 42,
) -> list[str]:
    """Tạo file subset QIDs phân tầng theo tỉ lệ có/không có đáp án."""
    records = read_jsonl(input_file)
    has_ans: list[str] = []
    no_ans: list[str] = []

    for r in records:
        qid = r["qid"]
        is_impossible = r.get("is_impossible", False)
        answers = (r.get("answers") or {}).get("text") or []
        if is_impossible or not answers:
            no_ans.append(qid)
        else:
            has_ans.append(qid)

    rng = random.Random(seed)
    rng.shuffle(has_ans)
    rng.shuffle(no_ans)

    total_records = len(records)
    ratio_has = len(has_ans) / total_records
    n_has = int(round(n_samples * ratio_has))
    n_no = n_samples - n_has

    selected_has = has_ans[:n_has]
    selected_no = no_ans[:n_no]

    selected_qids = selected_has + selected_no
    rng.shuffle(selected_qids)

    out_p = Path(output_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for qid in selected_qids:
            f.write(f"{qid}\n")

    print(
        f"[make_subset] Đã tạo thành công {out_p} gồm {len(selected_qids)} QIDs: "
        f"{len(selected_has)} có đáp án ({len(selected_has) / len(selected_qids):.1%}), "
        f"{len(selected_no)} không có đáp án."
    )
    return selected_qids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy RAG pipeline cho ViQA-RAG.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rag/rag_hybrid.yaml",
        help="Đường dẫn file cấu hình YAML.",
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", help="Ghi đè cấu hình, dạng key=value."
    )
    parser.add_argument(
        "--make-subset",
        type=int,
        default=None,
        help="Tạo tập subset phân tầng với N mẫu rồi lưu vào subset_file.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Giới hạn số mẫu chạy (dùng khi thử nghiệm nhanh).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed ngẫu nhiên.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = _ROOT_DIR / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {config_path}")

    cfg = load_config(config_path, overrides=args.overrides)

    # 1. Xử lý tạo subset nếu có yêu cầu
    subset_file = cfg.get("eval", {}).get("subset_file")
    subset_file_path: Path | None = None
    if subset_file:
        subset_file_path = Path(subset_file)
        if not subset_file_path.is_absolute():
            subset_file_path = _ROOT_DIR / subset_file_path
    elif args.make_subset is not None:
        subset_file_path = _ROOT_DIR / "configs/rag/subsets/test1000_qids.txt"

    if args.make_subset is not None:
        assert subset_file_path is not None
        ref_source = cfg.get("eval", {}).get("references", "data/processed/viquad/test.jsonl")
        ref_path = Path(ref_source)
        if not ref_path.is_absolute():
            ref_path = _ROOT_DIR / ref_path

        if not ref_path.exists():
            raise FileNotFoundError(
                f"Chưa có file dữ liệu {ref_path} để tạo subset. Hãy chạy scripts/data/prepare_viquad.py trước."  # noqa: E501 (giu nguyen chuoi prompt/log)
            )

        make_stratified_subset(
            input_file=ref_path,
            output_file=subset_file_path,
            n_samples=args.make_subset,
            seed=args.seed or cfg.get("seed", 42),
        )

    # 2. Chuẩn bị dữ liệu câu hỏi
    eval_cfg = cfg.get("eval", {})
    split_name = eval_cfg.get("split", "test")
    ref_path_str = eval_cfg.get("references", f"data/processed/viquad/{split_name}.jsonl")
    ref_path = Path(ref_path_str)
    if not ref_path.is_absolute():
        ref_path = _ROOT_DIR / ref_path

    if not ref_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu câu hỏi tại: {ref_path}")

    all_questions = read_jsonl(ref_path)
    print(f"[run_rag] Đã nạp {len(all_questions)} câu hỏi từ {ref_path}")

    # Lọc theo subset nếu có
    if subset_file_path is not None and subset_file_path.exists():
        with subset_file_path.open(encoding="utf-8") as f:
            subset_qids = {line.strip() for line in f if line.strip()}
        questions = [q for q in all_questions if q.get("qid") in subset_qids]
        print(f"[run_rag] Đã lọc theo subset {subset_file_path}: còn lại {len(questions)} câu hỏi.")
    else:
        questions = all_questions

    if args.sample_size:
        questions = questions[: args.sample_size]
        print(f"[run_rag] Giới hạn sample-size: {len(questions)} câu.")

    # 3. Nạp Corpus (nếu có cấu hình)
    corpus_map = None
    corpus_cfg = cfg.get("corpus")
    if corpus_cfg:
        corpus_p = Path(corpus_cfg)
        if not corpus_p.is_absolute():
            corpus_p = _ROOT_DIR / corpus_p
        if corpus_p.exists():
            print(f"[run_rag] Đang nạp corpus từ {corpus_p}...")
            corpus_records = read_jsonl(corpus_p)
            corpus_map = {r["pid"]: r for r in corpus_records if "pid" in r}
            print(f"[run_rag] Nạp xong corpus: {len(corpus_map)} đoạn văn bản.")

    # 4. Nạp Qrels (dùng cho Oracle và kiểm tra)
    qrels_map = None
    qrels_cfg = eval_cfg.get("qrels")
    if qrels_cfg:
        qrels_p = Path(qrels_cfg)
        if not qrels_p.is_absolute():
            qrels_p = _ROOT_DIR / qrels_p
        if qrels_p.exists():
            qrels_records = read_jsonl(qrels_p)
            qrels_map = {
                r["qid"]: (r.get("pids") or r.get("gold_pids") or [])
                for r in qrels_records
                if "qid" in r
            }

    # 5. Dựng Retriever
    mode = cfg.get("mode", "rag")
    retriever = None
    retriever_name = None

    if mode == "rag":
        retriever_cfg_path = cfg.get("retriever_config")
        if not retriever_cfg_path:
            raise ValueError("Chế độ 'rag' yêu cầu cấu hình retriever_config.")
        ret_cfg_p = Path(retriever_cfg_path)
        if not ret_cfg_p.is_absolute():
            ret_cfg_p = _ROOT_DIR / ret_cfg_p

        print(f"[run_rag] Nạp cấu hình retriever từ {ret_cfg_p}...")
        r_cfg = load_config(ret_cfg_p)
        retriever = build_retriever(r_cfg)
        retriever_name = r_cfg.get("retriever", {}).get("name", "retriever")

    # 6. Dựng Generator
    gen_cfg = cfg.get("generator", {})
    gen_type = gen_cfg.get("type", "llm")
    generator = None

    if gen_type == "llm":
        generator = LLMGenerator(
            model_id=gen_cfg.get("model_id", "Qwen/Qwen2.5-7B-Instruct"),
            quantization=gen_cfg.get("quantization", "4bit"),
            adapter=gen_cfg.get("adapter"),
            gen_cfg={"max_new_tokens": gen_cfg.get("max_new_tokens", 128)},
        )
    else:
        raise ValueError(f"Loại generator '{gen_type}' chưa được hỗ trợ trong run_rag.py.")

    # 7. Khởi tạo RAGPipeline
    prompt_cfg = cfg.get("prompt", {})
    pipeline = RAGPipeline(
        retriever=retriever,
        generator=generator,
        prompt_version=prompt_cfg.get("version", "v1"),
        top_k=cfg.get("top_k", 5),
        mode=mode,
        corpus=corpus_map,
        retriever_name=retriever_name,
        adapter=gen_cfg.get("adapter"),
    )

    # 8. Xác định đường dẫn file đầu ra
    exp_id = cfg.get("exp_id", "E3_custom")
    out_dir_cfg = cfg.get("output_dir", f"outputs/rag/{exp_id}")
    out_dir = Path(out_dir_cfg)
    if not out_dir.is_absolute():
        out_dir = _ROOT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / f"{split_name}.jsonl"

    # Lưu cấu hình đã resolve
    save_config(cfg, out_dir / "config.yaml")

    # 9. Chạy pipeline (có cơ chế resume)
    batch_size = gen_cfg.get("batch_size", 8)
    pipeline.run(
        questions=questions,
        out_path=out_file,
        batch_size=batch_size,
        qrels=qrels_map,
    )

    print(f"\n[run_rag] Hoàn thành thí nghiệm {exp_id}!")
    print(f"File kết quả: {out_file}")
    print(f"Để đánh giá, chạy: python scripts/rag/eval_rag.py --config {args.config}")


if __name__ == "__main__":
    main()
