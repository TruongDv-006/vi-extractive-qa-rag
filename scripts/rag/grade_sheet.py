"""Bảng chấm tay E6.2: tạo CSV chưa chấm từ dự đoán RAG, hoặc tổng hợp CSV đã chấm vào JSON kết quả.

Ví dụ:
    # 1) Tạo bảng chấm trống (mỗi người chấm một bản)
    python scripts/rag/grade_sheet.py make --config configs/rag/rag_quyche_v3_cpu_lora.yaml \
        --out results/rag/annotations/E6.2_E6.2-cpu-1.5b-lora_human.csv
    # 2) Tổng hợp các bảng đã chấm vào results/rag/<exp_id>.json (khóa "manual_eval")
    python scripts/rag/grade_sheet.py summarize --config configs/rag/rag_quyche_v3_cpu_lora.yaml \
        --sheet llm=results/rag/annotations/E6.2_E6.2-cpu-1.5b-lora_llm.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from viqa.common.config import load_config  # noqa: E402
from viqa.common.io import read_jsonl, write_json  # noqa: E402
from viqa.common.paths import resolve  # noqa: E402
from viqa.evaluation.manual_grading import (  # noqa: E402
    build_grading_rows,
    read_grading_csv,
    summarize_grading,
    write_grading_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["make", "summarize"])
    parser.add_argument("--config", required=True, help="Config RAG của thí nghiệm.")
    parser.add_argument("--set", dest="overrides", action="append", help="Ghi đè key=value.")
    parser.add_argument("--out", help="make: đường dẫn CSV cần tạo.")
    parser.add_argument(
        "--sheet",
        action="append",
        default=[],
        help="summarize: <tên_người_chấm>=<csv>, lặp lại cho mỗi người chấm.",
    )
    parser.add_argument(
        "--note", default="", help="summarize: ghi chú trạng thái (vd. còn chờ người chấm 2)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(resolve(args.config), overrides=args.overrides)
    exp_id = cfg["exp_id"]
    split = cfg["eval"]["split"]

    if args.action == "make":
        if not args.out:
            raise SystemExit("make cần --out")
        preds = read_jsonl(resolve(cfg["output_dir"]) / f"{split}.jsonl")
        refs = read_jsonl(resolve(cfg["eval"]["references"]))
        corpus = {r["pid"]: r for r in read_jsonl(resolve(cfg["corpus"]))}
        rows = build_grading_rows(preds, refs, corpus)
        write_grading_csv(rows, resolve(args.out))
        print(f"[grade_sheet] Đã tạo {resolve(args.out)} với {len(rows)} câu.")
        return

    if not args.sheet:
        raise SystemExit("summarize cần ít nhất một --sheet tên=csv")
    result_path = resolve(cfg.get("results_dir", "results/rag")) / f"{exp_id}.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    annotators = {}
    for spec in args.sheet:
        name, _, csv_path = spec.partition("=")
        summary = summarize_grading(read_grading_csv(resolve(csv_path)))
        summary["sheet"] = csv_path
        annotators[name] = summary
        print(
            f"[grade_sheet] {name}: {summary['n_graded']}/{summary['n_total']} câu, "
            f"đúng {summary['accuracy_strict']}%, ảo giác {summary['hallucination_rate']}%"
        )
    payload["manual_eval"] = {
        "annotators": annotators,
        "n_annotators": len(annotators),
        "note": args.note,
    }
    write_json(payload, result_path)
    print(f"[grade_sheet] Đã ghi manual_eval vào {result_path}")


if __name__ == "__main__":
    main()
