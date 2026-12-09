"""Chạy retriever + extractive reader (E3.8) và ghi `outputs/rag/<exp_id>/<split>.jsonl`.

Task: T2-ALL-03 (TV1). Logic nằm trong `viqa.rag.reader_pipeline.ReaderPipeline`; script chỉ đọc
config, dựng retriever (factory của TV2) và `QAPredictor`, rồi gọi `run`.
Cần nhánh retrieval của TV2 (`viqa.retrieval`, `viqa.common`) và index đã dựng.

Cách chạy (Kaggle, GPU T4; chạy lại đúng lệnh sẽ tiếp tục từ chỗ bị ngắt):
    python scripts/rag/run_reader.py --config configs/rag/reader_hybrid.yaml
    python scripts/rag/eval_rag.py   --config configs/rag/reader_hybrid.yaml
Chạy thử nhanh: thêm `--sample-size 20 --set output_dir=outputs/rag/E3.8_smoke`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
# Đã có pyproject.toml nhưng vẫn giữ, theo quy ước chung của scripts/: chạy được trên
# Kaggle/Colab hoặc máy local mà không cần `pip install -e .`.
sys.path.insert(0, str(REPO_ROOT / "src"))

# Import sau khi thêm src/ vào sys.path (chạy được cả khi chưa `pip install -e .`), nên tắt E402.
from viqa.common.config import load_config, save_config  # noqa: E402
from viqa.common.io import read_jsonl  # noqa: E402
from viqa.qa.predictor import QAPredictor, load_null_threshold_from_results  # noqa: E402
from viqa.rag.reader_pipeline import ReaderPipeline  # noqa: E402
from viqa.retrieval.factory import build_retriever  # noqa: E402


def _path(value: str | Path) -> Path:
    """Đường dẫn tương đối trong config được hiểu là tính từ gốc repo."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_questions(cfg: dict[str, Any], sample_size: int | None) -> list[dict[str, Any]]:
    """Nạp câu hỏi theo `eval.split`/`eval.references`, lọc theo `eval.subset_file` nếu có."""
    eval_cfg = cfg.get("eval", {})
    split = eval_cfg.get("split", "test")
    questions = read_jsonl(_path(eval_cfg.get("references",
                                              f"data/processed/viquad/{split}.jsonl")))
    subset_file = eval_cfg.get("subset_file")
    if subset_file:
        lines = _path(subset_file).read_text(encoding="utf-8").splitlines()
        keep = {line.strip() for line in lines if line.strip()}
        questions = [q for q in questions if q["qid"] in keep]
        if len(questions) != len(keep):
            print(f"[run_reader] Cảnh báo: subset có {len(keep)} qid nhưng chỉ tìm thấy "
                  f"{len(questions)} trong references.")
    return questions[:sample_size] if sample_size else questions


def build_reader(cfg: dict[str, Any]) -> QAPredictor:
    """Nạp `QAPredictor` từ `generator.*` (checkpoint, config QA, ngưỡng τ)."""
    gen = cfg["generator"]
    qa_cfg = load_config(_path(gen["qa_config"])) if gen.get("qa_config") else None
    tau = gen.get("null_threshold")
    if tau is None and gen.get("null_threshold_from"):
        tau = load_null_threshold_from_results(_path(gen["null_threshold_from"]))
    return QAPredictor.from_pretrained(gen["reader_checkpoint"], cfg=qa_cfg,
                                       null_threshold=None if tau is None else float(tau))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="vd. configs/rag/reader_hybrid.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="ghi đè config, dạng khoa.con=gia_tri")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="chỉ chạy N câu đầu (chạy thử)")
    args = parser.parse_args()

    cfg = load_config(_path(args.config), overrides=args.overrides)
    if cfg.get("mode") != "reader" or cfg.get("generator", {}).get("type") != "reader":
        raise ValueError("Config phải có mode: reader và generator.type: reader")

    questions = load_questions(cfg, args.sample_size)
    print(f"[run_reader] {len(questions)} câu hỏi")

    retriever_cfg = load_config(_path(cfg["retriever_config"]))
    retriever = build_retriever(retriever_cfg)
    qa = build_reader(cfg)
    print(f"[run_reader] Reader {cfg['generator']['reader_checkpoint']} "
          f"({qa.model_type}, τ = {qa.null_threshold})")

    pipeline = ReaderPipeline(
        retriever=retriever,
        qa_predictor=qa,
        corpus=_path(cfg["corpus"]),
        top_k=int(cfg["top_k"]),
        reader_name=cfg["generator"]["reader_exp_id"],
        retriever_name=retriever_cfg.get("retriever", {}).get("name"),
        prompt_version=str(cfg.get("prompt", {}).get("version", "none")),
    )

    out_dir = _path(cfg.get("output_dir", f"outputs/rag/{cfg['exp_id']}"))
    out_file = out_dir / f"{cfg.get('eval', {}).get('split', 'test')}.jsonl"
    # Lưu config đã resolve kèm τ thực dùng để tái lập kết quả.
    save_config({**cfg, "resolved_null_threshold": qa.null_threshold}, out_dir / "config.yaml")
    pipeline.run(questions, out_file, batch_size=int(cfg["generator"].get("batch_size", 32)))
    print(f"[run_reader] Xong {cfg['exp_id']}: {out_file}")
    print(f"Đánh giá: python scripts/rag/eval_rag.py --config {args.config}")


if __name__ == "__main__":
    main()
