"""Sinh CSV retrieval từ JSON kết quả hiện có; không điền số thí nghiệm chưa chạy."""

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--results-dir", type=Path, default=root / "results" / "retrieval")
    parser.add_argument("--output", type=Path, default=root / "results/tables/retrieval.csv")
    args = parser.parse_args()
    rows = []
    for path in sorted(args.results_dir.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("module") != "retrieval" or "metrics" not in result:
            continue
        rows.append(
            {
                "exp_id": result["exp_id"],
                "split": result["split"],
                "source": path.name,
                **result["metrics"],
            }
        )
    fields = ["exp_id", "split", "source"] + sorted(
        {key for row in rows for key in row} - {"exp_id", "split", "source"}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Đã ghi {len(rows)} dòng vào {args.output}")


if __name__ == "__main__":
    main()
