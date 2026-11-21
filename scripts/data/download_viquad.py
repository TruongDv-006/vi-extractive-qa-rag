"""Tải UIT-ViQuAD 2.0 (bản mirror trên Hugging Face) về data/raw/viquad2/.

Task: T1-TV1-01 (TV1). Bản tối thiểu: chưa đọc --config vì viqa.common.config (T1-TV2-03)
chưa có. Khi có config thì chuyển các tham số dưới đây sang khóa `data.viquad.*`.

Kết quả:
    data/raw/viquad2/data/{train,validation,test}-00000-of-00001.parquet (file gốc từ HF)
    data/raw/viquad2/{train,validation,test}.jsonl                       (cùng nội dung, dễ đọc)
    data/raw/viquad2/SOURCE.txt                                          (nguồn, revision, checksum)

Cách chạy:
    python scripts/data/download_viquad.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# Mặc định: mirror taidng/UIT-ViQuAD2.0, cố định revision (commit sha) để lần nào tải cũng
# ra đúng một dữ liệu, kể cả khi người đăng sửa dataset sau này.
DEFAULT_HF_ID = "taidng/UIT-ViQuAD2.0"
DEFAULT_REVISION = "406f09a45cc106a8f7b7fd0c25078883fe58cb1f"
SPLITS = ("train", "validation", "test")
REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256_of(path: Path) -> str:
    """Tính checksum SHA-256 của file (đọc theo khối để không tốn RAM)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_jsonable(row: dict) -> dict:
    """Đổi một dòng parquet sang dict ghi được ra JSON.

    `answers`/`plausible_answers` trong parquet có dạng {"text": [...], "answer_start": [...]},
    giữ nguyên dạng này (giống SQuAD trên HF); prepare_viquad (T1-TV1-04) sẽ chuẩn hóa sau.
    """
    out: dict = {}
    for key, value in row.items():
        if isinstance(value, dict):
            out[key] = {k: list(v) if v is not None else [] for k, v in value.items()}
        else:
            out[key] = value
    return out


def _spans(row: dict, field: str) -> list[tuple[str, int]]:
    """Lấy danh sách (text, answer_start) của một trường đáp án.

    Trường hợp biên: ở mirror này, câu có đáp án có `plausible_answers = None`, và split test
    (không công bố nhãn) có cả `answers = None`. Coi None như danh sách rỗng.
    """
    ans = row.get(field) or {}
    return list(zip(ans.get("text") or [], ans.get("answer_start") or [], strict=False))


def split_stats(rows: list[dict]) -> dict:
    """Thống kê nhanh một split để kiểm tra dữ liệu (bước 3 của T1-TV1-01)."""
    n = len(rows)
    n_impossible = sum(bool(r.get("is_impossible")) for r in rows)
    n_has_answer_text = sum(len(_spans(r, "answers")) > 0 for r in rows)
    # "Có nhãn" = có answers (câu có đáp án) hoặc plausible_answers (câu không đáp án).
    n_labeled = sum(
        len(_spans(r, "answers")) > 0 or len(_spans(r, "plausible_answers")) > 0 for r in rows
    )
    # Kiểm tra offset: context[start:start+len(text)] phải đúng bằng text.
    n_spans = n_bad_offset = 0
    for r in rows:
        for field in ("answers", "plausible_answers"):
            for text, start in _spans(r, field):
                n_spans += 1
                if r["context"][start : start + len(text)] != text:
                    n_bad_offset += 1
    return {
        "num_questions": n,
        "num_titles": len({r["title"] for r in rows}),
        "num_contexts": len({r["context"] for r in rows}),
        "num_impossible": n_impossible,
        "pct_impossible": round(100 * n_impossible / n, 2) if n else 0.0,
        "num_with_answers": n_has_answer_text,
        "num_labeled": n_labeled,
        "num_spans": n_spans,
        "num_bad_offset": n_bad_offset,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-id", default=DEFAULT_HF_ID, help="id dataset trên HF Hub")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="commit sha của dataset")
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "viquad2", help="thư mục ra"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_lines = [
        f"dataset: https://huggingface.co/datasets/{args.hf_id}",
        f"revision: {args.revision}",
        f"downloaded_at: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "note: ban mirror tren HF, khong phai ban phat hanh chinh thuc cua UIT NLP",
        "",
        "files (sha256):",
    ]
    all_stats = {}
    for split in SPLITS:
        filename = f"data/{split}-00000-of-00001.parquet"
        parquet_path = Path(
            hf_hub_download(
                repo_id=args.hf_id,
                repo_type="dataset",
                filename=filename,
                revision=args.revision,
                local_dir=args.out_dir,
            )
        )
        rows = [to_jsonable(r) for r in pq.read_table(parquet_path).to_pylist()]

        jsonl_path = args.out_dir / f"{split}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        for p in (parquet_path, jsonl_path):
            source_lines.append(f"  {sha256_of(p)}  {p.relative_to(args.out_dir).as_posix()}")
        all_stats[split] = split_stats(rows)

    source_lines += ["", "stats:", json.dumps(all_stats, ensure_ascii=False, indent=2)]
    (args.out_dir / "SOURCE.txt").write_text("\n".join(source_lines) + "\n", encoding="utf-8")

    print(f"Đã tải {args.hf_id}@{args.revision[:8]} vào {args.out_dir}")
    print(f"{'split':<11}{'câu hỏi':>9}{'bài':>6}{'đoạn':>7}{'%NoAns':>8}"
          f"{'có nhãn':>9}{'lệch offset':>13}")
    for split, s in all_stats.items():
        print(f"{split:<11}{s['num_questions']:>9}{s['num_titles']:>6}{s['num_contexts']:>7}"
              f"{s['pct_impossible']:>8}{s['num_labeled']:>9}{s['num_bad_offset']:>13}")


if __name__ == "__main__":
    main()
