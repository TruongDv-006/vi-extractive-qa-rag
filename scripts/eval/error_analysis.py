"""Phân tích lỗi Extractive QA cho một thí nghiệm đã có dự đoán (chạy trên CPU, vài giây).

Task: T3-TV1-03 (TV1). Logic nằm trong `viqa.evaluation.error_analysis`.

Đầu vào mặc định: `outputs/qa/<exp>/predictions_<split>.json` (do eval_qa.py ghi) và
`data/processed/viquad/<split>.jsonl`. Đầu ra:
- `results/qa/<exp>_breakdown.json`: chỉ số tổng hợp (có commit);
- `outputs/qa/<exp>/failures_<split>.csv`: ví dụ lỗi kèm văn bản ViQuAD (KHÔNG commit vì giấy
  phép ViQuAD), cột `note` để trống cho người phân tích ghi lời giải thích.

Cách chạy:
    python scripts/eval/error_analysis.py --exp E1.3
    python scripts/eval/error_analysis.py --exp E1.2 --split test --n-failures 20
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Giữ để script chạy được trên Kaggle/Colab mà không cần `pip install -e .` (như các script khác).
sys.path.insert(0, str(REPO_ROOT / "src"))

from viqa.common.io import read_json, read_jsonl, write_json  # noqa: E402
from viqa.common.paths import resolve  # noqa: E402
from viqa.evaluation.error_analysis import analyze, context_snippet, select_failures  # noqa: E402

FAILURE_COLUMNS = ("qid", "outcome", "question_type", "f1", "question", "golds", "pred",
                   "context_snippet", "note")


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True)
        return out.stdout.strip()
    except OSError:
        return ""


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exp", required=True, help="exp_id đã có dự đoán, vd. E1.3")
    parser.add_argument("--split", default="test", help="split của dự đoán (mặc định test)")
    parser.add_argument("--predictions", type=Path, default=None,
                        help="mặc định outputs/qa/<exp>/predictions_<split>.json")
    parser.add_argument("--references", type=Path, default=None,
                        help="mặc định data/processed/viquad/<split>.jsonl")
    parser.add_argument("--n-failures", type=int, default=10, help="số ví dụ lỗi xuất ra CSV")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pred_path = args.predictions or resolve(f"outputs/qa/{args.exp}/predictions_{args.split}.json")
    ref_path = args.references or resolve(f"data/processed/viquad/{args.split}.jsonl")
    predictions = read_json(pred_path)
    references = read_jsonl(ref_path)
    summary, rows = analyze(predictions, references)

    result = {
        "exp_id": f"{args.exp}_breakdown",
        "module": "qa",
        "description": f"Phân tích lỗi QA của {args.exp} trên {args.split}",
        "owner": "tv1",
        "date": date.today().isoformat(),
        "source_exp": args.exp,
        "split": args.split,
        "predictions": _relative(pred_path),
        "git_commit": _git_commit(),
        **summary,
    }
    out_json = resolve(f"results/qa/{args.exp}_breakdown.json")
    write_json(result, out_json)

    failures = select_failures(rows, n=args.n_failures, seed=args.seed)
    out_csv = resolve(f"outputs/qa/{args.exp}/failures_{args.split}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:  # BOM để Excel đọc đúng dấu
        writer = csv.DictWriter(f, fieldnames=FAILURE_COLUMNS)
        writer.writeheader()
        for r in failures:
            anchor = r["golds"][0] if r["golds"] else r["pred"]
            writer.writerow({
                "qid": r["qid"], "outcome": r["outcome"], "question_type": r["question_type"],
                "f1": round(r["f1"], 3), "question": r["question"],
                "golds": " | ".join(r["golds"]), "pred": r["pred"],
                "context_snippet": context_snippet(r["context"], anchor), "note": "",
            })

    print(f"{args.exp} ({args.split}): n={summary['n']}, EM={summary['exact']}, "
          f"F1={summary['f1']}")
    print("Kết cục:", {k: v["n"] for k, v in summary["confusion"]["outcomes"].items()})
    print("F1 theo loại câu hỏi:")
    for g in summary["by_question_type"]:
        print(f"  {g['group']:<9} n={g['n']:>4} ({g['share']:>5}%)  NoAns={g['n_no_ans']:>4}  "
              f"EM={g['exact']:>6}  F1={g['f1']:>6}")
    print("Đã ghi", _relative(out_json), "và", _relative(out_csv))


if __name__ == "__main__":
    main()
