"""Đọc UIT-ViQuAD 2.0, chuẩn hóa, sửa offset, gán ID và chia split theo bài viết.

Task: T1-TV1-04 (TV1). Đặc tả: docs/03 §2, §3.1, §4 và docs/modules/02 §4.2.

Luồng xử lý (gọi từ scripts/data/prepare_viquad.py):
    load_raw(train gốc) + load_raw(dev gốc) → assign_ids(train + dev)
    → split_by_title(train) → (train, val); test = dev chính thức.

Các trường hợp biên đã gặp trên bản mirror `taidng/UIT-ViQuAD2.0`:
- `id`/`uit_id` **trùng nhau giữa train và dev** (mỗi file đánh số lại từ đầu), nên `qid` phải
  thêm tiền tố split gốc để duy nhất: `train_uit_000001`, `dev_uit_000001`.
- Câu có đáp án có `plausible_answers = None`; split test của mirror có `answers = None`.
- Khoảng 1% span có `answer_start` lệch (đa số lệch 1 ký tự) so với `context`.
- Một số context chứa ký tự ẩn (zero-width), một số câu hỏi chưa ở dạng NFC.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

# Ký tự "ẩn": zero-width space/non-joiner/joiner, word joiner, BOM, soft hyphen.
_INVISIBLE_RE = re.compile("[​‌‍⁠﻿­]")
_SPACES_RE = re.compile(r"\s+")

SPLIT_ORIGINS = ("train", "dev")


def _normalize_unicode(text: str) -> str:
    """NFC và bỏ ký tự ẩn. **Không** gộp khoảng trắng.

    Không dùng `viqa.text.normalize_unicode` (TV2), vì hàm đó gộp khoảng trắng; lý do dưới đây.

    Vì sao không gộp khoảng trắng ở đây: hàm này dùng cho `context`, nơi `answer_start` là
    offset ký tự. Gộp khoảng trắng làm dịch offset ở mọi vị trí phía sau, và nếu `context` và
    đáp án bị gộp theo cách khác nhau thì đáp án không còn khớp. Giữ nguyên khoảng trắng thì
    văn bản lưu gần với bản gốc nhất; việc gộp khoảng trắng để so khớp đã nằm trong
    `normalize_for_match` (dùng khi tính metric và index), không cần ghi đè dữ liệu lưu trữ.
    Câu hỏi không có offset nên được gộp khoảng trắng riêng (xem `_normalize_question`).
    """
    return _INVISIBLE_RE.sub("", unicodedata.normalize("NFC", text))


def _normalize_question(text: str) -> str:
    """Chuẩn hóa câu hỏi: như `_normalize_unicode` rồi gộp khoảng trắng và bỏ khoảng trắng đầu/cuối.

    Câu hỏi không có offset nào trỏ vào nên gộp khoảng trắng là an toàn.
    """
    return _SPACES_RE.sub(" ", _normalize_unicode(text)).strip()


def fix_answer_start(context: str, answer_text: str, orig_start: int) -> int:
    """Trả vị trí của `answer_text` trong `context` gần `orig_start` nhất, hoặc -1 nếu không có.

    - Nếu `context[orig_start:orig_start + len(answer_text)] == answer_text` thì giữ nguyên.
    - Ngược lại tìm **mọi** lần xuất hiện và chọn lần có |vị trí − orig_start| nhỏ nhất (hòa thì
      chọn lần đứng trước). Không chọn lần xuất hiện đầu tiên, vì đáp án (vd. một con số) có thể
      xuất hiện nhiều lần trong đoạn và chỉ một lần đúng ngữ cảnh câu hỏi.
    - Đáp án rỗng thì trả -1.
    """
    if not answer_text:
        return -1
    if 0 <= orig_start and context[orig_start : orig_start + len(answer_text)] == answer_text:
        return orig_start
    best = -1
    pos = context.find(answer_text)
    while pos != -1:
        if best == -1 or abs(pos - orig_start) < abs(best - orig_start):
            best = pos
        pos = context.find(answer_text, pos + 1)
    return best


def _empty_answers() -> dict[str, list]:
    return {"text": [], "answer_start": []}


def _new_report() -> dict[str, int]:
    return {
        "num_raw_questions": 0,
        "num_spans": 0,
        "num_spans_fixed": 0,
        "num_spans_dropped": 0,
        "num_questions_dropped": 0,
    }


def _clean_spans(
    raw_context: str, context: str, raw_answers: dict | None, report: dict[str, int]
) -> dict[str, list]:
    """Chuẩn hóa đáp án và tính lại `answer_start` trên `context` đã chuẩn hóa.

    Offset gốc được ánh xạ sang văn bản mới bằng `len(normalize(raw_context[:start]))`: chuẩn
    hóa NFC hay bỏ ký tự ẩn chỉ làm **ngắn** phần đứng trước, nên độ dài phần tiền tố sau chuẩn
    hóa chính là offset mới. Sau đó `fix_answer_start` sửa các span vốn đã lệch trong dữ liệu gốc.
    Span không tìm thấy trong `context` bị bỏ.
    """
    out = _empty_answers()
    raw_answers = raw_answers or {}
    texts = raw_answers.get("text") or []
    starts = raw_answers.get("answer_start") or []
    # strict=False: giữ hành vi cũ nếu dữ liệu gốc có số text và answer_start lệch nhau.
    for raw_text, raw_start in zip(texts, starts, strict=False):
        report["num_spans"] += 1
        text = _normalize_unicode(raw_text)
        mapped = len(_normalize_unicode(raw_context[: max(int(raw_start), 0)]))
        start = fix_answer_start(context, text, mapped)
        if start == -1:
            report["num_spans_dropped"] += 1
            continue
        if start != mapped:
            report["num_spans_fixed"] += 1
        out["text"].append(text)
        out["answer_start"].append(start)
    return out


def _iter_raw_rows(path: Path) -> list[dict[str, Any]]:
    """Đọc file gốc thành danh sách dòng phẳng (giống định dạng của mirror trên HF).

    Hỗ trợ hai định dạng:
    - JSONL phẳng (mirror HF): mỗi dòng có `id`, `uit_id`, `title`, `context`, `question`,
      `answers{text, answer_start}`, `is_impossible`, `plausible_answers`.
    - JSON lồng kiểu SQuAD 2.0: `data → paragraphs → qas`, đáp án là list `{text, answer_start}`.
    """
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def to_columns(items: list[dict] | None) -> dict[str, list]:
        items = items or []
        return {
            "text": [a["text"] for a in items],
            "answer_start": [a["answer_start"] for a in items],
        }

    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for article in data["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                rows.append(
                    {
                        "id": qa["id"],
                        "title": article["title"],
                        "context": para["context"],
                        "question": qa["question"],
                        "answers": to_columns(qa.get("answers")),
                        "is_impossible": bool(qa.get("is_impossible", False)),
                        "plausible_answers": to_columns(qa.get("plausible_answers")),
                    }
                )
    return rows


def load_raw(
    path: str | Path, split_origin: str = "train", report: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """Đọc một split gốc và trả bản ghi theo schema 3.1 (chưa có `doc_id`/`pid`).

    Args:
        path: file JSONL phẳng (mirror HF) hoặc JSON lồng kiểu SQuAD.
        split_origin: `"train"` hoặc `"dev"`; ghi vào `split_origin` và làm tiền tố của `qid`.
        report: nếu truyền dict vào thì hàm cộng dồn thống kê sửa/bỏ span vào đó.

    Quy tắc:
    - `qid = f"{split_origin}_{uit_id}"` (hoặc `id` nếu không có `uit_id`), vì ID gốc trùng nhau
      giữa train và dev.
    - Câu có đáp án mà **mọi** span đều không tìm thấy trong `context` bị bỏ cả câu (không thể
      huấn luyện hay chấm điểm đúng). Câu không có đáp án vẫn giữ, chỉ bỏ span nhiễu hỏng.
    """
    if split_origin not in SPLIT_ORIGINS:
        raise ValueError(f"split_origin phải thuộc {SPLIT_ORIGINS}, nhận {split_origin!r}")
    if report is None:
        report = _new_report()
    else:
        for key, value in _new_report().items():
            report.setdefault(key, value)

    records = []
    for row in _iter_raw_rows(Path(path)):
        report["num_raw_questions"] += 1
        raw_context = row["context"]
        context = _normalize_unicode(raw_context)
        is_impossible = bool(row.get("is_impossible", False))
        answers = _clean_spans(raw_context, context, row.get("answers"), report)
        plausible = _clean_spans(raw_context, context, row.get("plausible_answers"), report)

        if is_impossible:
            answers = _empty_answers()  # câu không đáp án: answers luôn rỗng
        elif not answers["text"]:
            report["num_questions_dropped"] += 1
            continue

        raw_id = row.get("uit_id") or row["id"]
        record: dict[str, Any] = {
            "qid": f"{split_origin}_{raw_id}",
            "title": _normalize_question(row["title"]),
            "doc_id": "",
            "pid": "",
            "context": context,
            "question": _normalize_question(row["question"]),
            "answers": answers,
            "is_impossible": is_impossible,
        }
        if plausible["text"]:
            record["plausible_answers"] = plausible
        record["split_origin"] = split_origin
        records.append(record)
    return records


def assign_ids(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gán `doc_id` và `pid` (sửa tại chỗ và trả lại chính danh sách đó).

    - `doc_id = vqd_{doc_idx:04d}`: `doc_idx` theo thứ tự xuất hiện đầu tiên của `title`. Phải
      truyền vào train gốc **rồi** dev gốc để đúng quy ước docs/03 §4.
    - `pid = vq_{doc_idx:04d}_{para_idx:03d}`: `para_idx` theo thứ tự xuất hiện của đoạn trong bài.
      Đoạn có nội dung trùng hệt (đã NFC) dùng chung một `pid`, kể cả khi nằm ở bài khác.
    - Chỉ phụ thuộc thứ tự bản ghi đầu vào nên chạy lại cho ra cùng ID (deterministic).
    """
    doc_ids: dict[str, int] = {}
    para_count: dict[int, int] = {}
    pid_of_context: dict[str, str] = {}
    for rec in records:
        doc_idx = doc_ids.setdefault(rec["title"], len(doc_ids))
        rec["doc_id"] = f"vqd_{doc_idx:04d}"
        pid = pid_of_context.get(rec["context"])
        if pid is None:
            para_idx = para_count.get(doc_idx, 0)
            para_count[doc_idx] = para_idx + 1
            pid = f"vq_{doc_idx:04d}_{para_idx:03d}"
            pid_of_context[rec["context"]] = pid
        rec["pid"] = pid
    return records


def split_by_title(
    records: list[dict[str, Any]], val_ratio: float = 0.1, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tách (train, val) theo **bài viết** để không rò rỉ ngữ cảnh giữa hai tập.

    `val_ratio` là tỉ lệ **số bài viết** (không phải số câu hỏi). Danh sách title được sắp xếp
    trước khi xáo bằng `random.Random(seed)` nên kết quả không phụ thuộc thứ tự bản ghi hay
    `PYTHONHASHSEED`. Thứ tự bản ghi trong mỗi tập giữ nguyên như đầu vào.
    """
    titles = sorted({r["title"] for r in records})
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio phải trong [0, 1), nhận {val_ratio}")
    n_val = round(len(titles) * val_ratio)
    if val_ratio > 0 and len(titles) > 1:
        n_val = min(max(n_val, 1), len(titles) - 1)
    random.Random(seed).shuffle(titles)
    val_titles = set(titles[:n_val])
    train = [r for r in records if r["title"] not in val_titles]
    val = [r for r in records if r["title"] in val_titles]
    return train, val


def _num_syllables(text: str) -> int:
    """Số âm tiết, xấp xỉ bằng số token tách theo khoảng trắng."""
    return len(text.split())


def compute_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Thống kê cho data card: số bài, đoạn, câu hỏi, % không đáp án, độ dài trung bình (âm tiết).

    Độ dài đoạn tính trên các đoạn **duy nhất** (theo `pid`); độ dài đáp án tính trên đáp án đầu
    tiên của các câu có đáp án.
    """
    n = len(records)
    contexts = {r["pid"] or r["context"]: r["context"] for r in records}
    n_impossible = sum(r["is_impossible"] for r in records)
    answer_lens = [_num_syllables(r["answers"]["text"][0]) for r in records if r["answers"]["text"]]

    def mean(values: list[int]) -> float:
        return round(sum(values) / len(values), 2) if values else 0.0

    return {
        "num_titles": len({r["title"] for r in records}),
        "num_paragraphs": len(contexts),
        "num_questions": n,
        "num_impossible": n_impossible,
        "pct_impossible": round(100 * n_impossible / n, 2) if n else 0.0,
        "avg_context_syllables": mean([_num_syllables(c) for c in contexts.values()]),
        "avg_question_syllables": mean([_num_syllables(r["question"]) for r in records]),
        "avg_answer_syllables": mean(answer_lens),
    }
