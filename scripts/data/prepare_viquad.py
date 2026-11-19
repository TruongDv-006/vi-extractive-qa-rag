"""Tạo split cố định của UIT-ViQuAD 2.0: data/processed/viquad/{train,val,test}.jsonl.

Task: T1-TV1-04 (TV1). Logic nằm trong `viqa.data.viquad`; script chỉ đọc tham số và ghi file.
Bản tối thiểu: chưa đọc --config vì viqa.common.config (T1-TV2-03) chưa có. Khi có config thì
chuyển các tham số sang khóa `data.val_ratio`, `data.split_seed`.

- train, val: tách từ train gốc theo title (val ≈ 10% số bài viết, seed 42).
- test: split validation của mirror (= dev chính thức). Split test của mirror không có nhãn
  nên không dùng.

Cách chạy:
    python scripts/data/download_viquad.py      # nếu chưa có data/raw/viquad2/
    python scripts/data/prepare_viquad.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# TODO(TV1): bỏ dòng này khi đã có pyproject.toml và `pip install -e .` (T1-TV2-01).
sys.path.insert(0, str(REPO_ROOT / "src"))

from viqa.data.viquad import (  # noqa: E402
    assign_ids,
    compute_stats,
    load_raw,
    split_by_title,
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    """Ghi JSONL UTF-8. TODO(TV1): thay bằng `viqa.common.io.write_jsonl` khi TV2 merge."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "viquad2")
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "viquad"
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="tỉ lệ số bài viết làm val")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_file = args.raw_dir / "train.jsonl"
    dev_file = args.raw_dir / "validation.jsonl"
    for f in (train_file, dev_file):
        if not f.exists():
            sys.exit(f"Không thấy {f}. Chạy scripts/data/download_viquad.py trước.")

    reports = {"train": {}, "dev": {}}
    train_raw = load_raw(train_file, "train", reports["train"])
    dev_raw = load_raw(dev_file, "dev", reports["dev"])
    assign_ids(train_raw + dev_raw)  # train gốc trước, dev sau (quy ước doc_idx ở docs/03 §4)

    train, val = split_by_title(train_raw, args.val_ratio, args.seed)
    splits = {"train": train, "val": val, "test": dev_raw}

    # Kiểm tra an toàn: không title nào nằm ở hai split; qid duy nhất.
    titles = {name: {r["title"] for r in recs} for name, recs in splits.items()}
    assert not titles["train"] & titles["val"], "rò rỉ title giữa train và val"
    assert not titles["train"] & titles["test"], "rò rỉ title giữa train và test"
    all_qids = [r["qid"] for recs in splits.values() for r in recs]
    assert len(all_qids) == len(set(all_qids)), "qid bị trùng"

    stats = {name: compute_stats(recs) for name, recs in splits.items()}
    for name, recs in splits.items():
        _write_jsonl(args.out_dir / f"{name}.jsonl", recs)
    summary = {
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "load_report": reports,
        "stats": stats,
    }
    (args.out_dir / "stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Đã ghi {args.out_dir}/{{train,val,test}}.jsonl (seed={args.seed})")
    for origin, rep in reports.items():
        print(
            f"[{origin}] câu gốc={rep['num_raw_questions']} span={rep['num_spans']} "
            f"sửa offset={rep['num_spans_fixed']} bỏ span={rep['num_spans_dropped']} "
            f"bỏ câu={rep['num_questions_dropped']}"
        )
    header = f"{'split':<6}{'bài':>6}{'đoạn':>7}{'câu hỏi':>9}{'%NoAns':>8}"
    print(header + f"{'đoạn(âm tiết)':>15}{'hỏi':>7}{'đáp án':>8}")
    for name, s in stats.items():
        print(
            f"{name:<6}{s['num_titles']:>6}{s['num_paragraphs']:>7}{s['num_questions']:>9}"
            f"{s['pct_impossible']:>8}{s['avg_context_syllables']:>15}"
            f"{s['avg_question_syllables']:>7}{s['avg_answer_syllables']:>8}"
        )


if __name__ == "__main__":
    main()
