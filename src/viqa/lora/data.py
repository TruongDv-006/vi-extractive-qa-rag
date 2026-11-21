"""Dựng dữ liệu SFT (hội thoại có trích dẫn `[i]`) từ ViQuAD train để fine-tune QLoRA.

Task: T2-TV1-07 (TV1). Đặc tả: docs/03 §3.8 và docs/modules/06-lora.md §4.

Mỗi câu hỏi train trở thành một mẫu SFT:
    tài liệu = đoạn đúng + 2–4 đoạn nhiễu (BM25, đã lọc) → xáo thứ tự → đánh số [1]..[k]
    user      = cùng template RAG với `viqa.generation.prompts` (prompt_version v1)
    assistant = "<đáp án> [i]" (i = vị trí đoạn đúng), hoặc câu từ chối chuẩn nếu không có đáp án.

Module này **thuần** (không đọc file, không import code retrieval/generation): prompt builder và
retriever được **truyền vào** dưới dạng hàm (dependency injection). Nhờ vậy test chạy trên CPU
với hàm giả, còn `scripts/lora/build_sft_data.py` nối với BM25 (TV2) và `prompts.py` (TV3) thật.

Quy ước cho câu không có đáp án (`is_impossible = true`): vẫn đưa **đoạn gốc** của câu hỏi vào
(đoạn mà người gán nhãn viết câu hỏi dựa trên, nhưng không chứa đáp án), cộng đoạn nhiễu. Câu trả
lời là câu từ chối, và `gold_position` vẫn là vị trí đoạn gốc (chỉ để kiểm tra/phân tích, không
xuất hiện trong câu trả lời).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from viqa.data.viquad import split_by_title
from viqa.evaluation.qa_metrics import normalize_answer

# Câu từ chối chuẩn (CLAUDE.md §6), trùng với `REFUSAL_RESPONSE` trong generation/prompts.py.
REFUSAL = "Không tìm thấy thông tin trong tài liệu."

# (câu hỏi, danh sách đoạn {"pid", "title", "text"}) → messages [system, ..., user].
FormatPrompt = Callable[[str, list[dict[str, Any]]], list[dict[str, str]]]
# (câu hỏi, k) → danh sách pid xếp hạng giảm dần (top-k của retriever).
RetrievePids = Callable[[str, int], list[str]]

_CITATION_RE = re.compile(r"\[(\d+)\]")
_REQUIRED_KEYS = ("id", "messages", "is_impossible", "source_qid", "prompt_version")


def passages_from_records(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Gom các đoạn văn (theo `pid`) từ bản ghi QA thành kho đoạn cho BM25 và prompt.

    Chỉ nên gọi với bản ghi **train**: như vậy đoạn nhiễu không bao giờ lấy từ val/test.
    Trả về `{pid: {"pid", "doc_id", "title", "text"}}`, thứ tự theo lần xuất hiện đầu tiên.
    """
    passages: dict[str, dict[str, Any]] = {}
    for rec in records:
        pid = rec["pid"]
        if pid in passages:
            if passages[pid]["text"] != rec["context"]:
                raise ValueError(f"pid {pid} ứng với hai đoạn văn khác nhau")
            continue
        passages[pid] = {
            "pid": pid,
            "doc_id": rec["doc_id"],
            "title": rec["title"],
            "text": rec["context"],
        }
    return passages


def split_train_for_sft(
    records: list[dict[str, Any]], val_title_ratio: float, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tách split **train ViQuAD** thành (pool SFT-train, pool SFT-val) theo bài viết (title).

    Val SFT chỉ dùng để theo dõi loss; lấy từ chính train (không đụng val/test ViQuAD vì val
    dùng để tune ngưỡng/chọn mô hình, test để báo cáo). Tách theo title (dùng lại
    `split_by_title`) để câu hỏi val SFT không có cùng đoạn văn với câu hỏi train SFT, nếu không
    loss val sẽ đánh giá thấp mức overfit.
    """
    return split_by_title(records, val_ratio=val_title_ratio, seed=seed)


def check_no_leakage(source_ids: Iterable[str], forbidden_ids: Iterable[str]) -> None:
    """Báo lỗi nếu có ID (qid hoặc pid) nào của val/test lọt vào dữ liệu SFT."""
    leaked = sorted(set(source_ids) & set(forbidden_ids))
    if leaked:
        preview = ", ".join(leaked[:5])
        raise ValueError(f"{len(leaked)} ID của val/test lọt vào dữ liệu SFT, vd. {preview}")


def answer_texts(record: Mapping[str, Any]) -> list[str]:
    """Các chuỗi đáp án dùng để lọc đoạn nhiễu.

    Câu có đáp án: `answers.text`. Câu không có đáp án: `plausible_answers.text` (nếu có), vì
    một đoạn khác chứa đáp án "gần đúng" có thể thực sự trả lời được câu hỏi, khi đó nhãn từ
    chối sẽ sai.
    """
    key = "plausible_answers" if record["is_impossible"] else "answers"
    field = record.get(key) or {}
    return [t for t in field.get("text", []) if t and t.strip()]


def contains_answer(text: str, answers: Iterable[str]) -> bool:
    """Đoạn `text` có chứa (sau `normalize_answer`) một trong các đáp án hay không.

    So khớp theo ranh giới âm tiết (bọc khoảng trắng hai đầu) để "19" không khớp "1945".
    Đáp án chuẩn hóa thành chuỗi rỗng (toàn dấu câu) bị bỏ qua.
    """
    haystack = f" {normalize_answer(text)} "
    for ans in answers:
        needle = normalize_answer(ans)
        if needle and f" {needle} " in haystack:
            return True
    return False


def select_distractors(
    candidate_pids: Iterable[str],
    gold_pid: str,
    passages: Mapping[str, Mapping[str, Any]],
    answers: list[str],
    n: int,
    exclude_doc_id: str | None = None,
    counter: Counter | None = None,
) -> list[dict[str, Any]]:
    """Chọn tối đa `n` đoạn nhiễu theo thứ tự xếp hạng của retriever (khó nhất trước).

    Loại: đoạn đúng (`gold_pid`), pid không có trong kho (vd. ngoài train), pid trùng lặp,
    đoạn chứa đáp án (tránh "đoạn nhiễu nhưng thực ra đúng"), và nếu có `exclude_doc_id` thì
    loại cả đoạn cùng bài viết. `counter` (tùy chọn) đếm lý do loại để in thống kê.
    """
    chosen: list[dict[str, Any]] = []
    seen = {gold_pid}
    for pid in candidate_pids:
        if len(chosen) >= n:
            break
        if pid in seen:
            continue
        seen.add(pid)
        passage = passages.get(pid)
        if passage is None:
            reason = "not_in_pool"
        elif exclude_doc_id is not None and passage["doc_id"] == exclude_doc_id:
            reason = "same_doc"
        elif contains_answer(passage["text"], answers):
            reason = "contains_answer"
        else:
            chosen.append(dict(passage))
            continue
        if counter is not None:
            counter[f"dropped_{reason}"] += 1
    return chosen


def format_answer(answer: str, position: int) -> str:
    """Câu trả lời mẫu dạng `"<đáp án> [i]"`, giống few-shot của prompts v1 (vd. `"1765 [1]"`)."""
    return f"{answer.strip()} [{position}]"


def build_sft_example(
    record: Mapping[str, Any],
    distractors: list[dict[str, Any]],
    format_prompt: FormatPrompt,
    rng: random.Random,
    prompt_version: str,
    refusal: str = REFUSAL,
) -> dict[str, Any]:
    """Dựng một mẫu SFT (schema docs/03 §3.8) từ một bản ghi QA và các đoạn nhiễu đã chọn.

    Đoạn đúng và đoạn nhiễu được xáo bằng `rng` để đoạn đúng không luôn ở `[1]` (nếu không,
    mô hình học "luôn trích [1]" thay vì tìm đoạn chứa đáp án).
    """
    gold = {
        "pid": record["pid"],
        "doc_id": record["doc_id"],
        "title": record["title"],
        "text": record["context"],
    }
    docs = [gold, *distractors]
    rng.shuffle(docs)
    gold_position = next(i for i, d in enumerate(docs, start=1) if d["pid"] == record["pid"])

    prompt_passages = [{"pid": d["pid"], "title": d["title"], "text": d["text"]} for d in docs]
    messages = [dict(m) for m in format_prompt(record["question"], prompt_passages)]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("format_prompt phải trả về messages kết thúc bằng lượt 'user'")

    if record["is_impossible"]:
        reply = refusal
    else:
        reply = format_answer(record["answers"]["text"][0], gold_position)
    messages.append({"role": "assistant", "content": reply})
    return {
        "id": f"sft_{record['qid']}",
        "messages": messages,
        "is_impossible": bool(record["is_impossible"]),
        "source_qid": record["qid"],
        "gold_position": gold_position,
        "prompt_version": prompt_version,
    }


def compute_quotas(
    records: list[Mapping[str, Any]], n_examples: int, unanswerable_ratio: float | None
) -> tuple[int, int]:
    """Số mẫu (có đáp án, không có đáp án) cần lấy.

    `unanswerable_ratio = None` giữ tỉ lệ như dữ liệu gốc (E5.1); một số trong [0, 1] ép tỉ lệ
    (E5.2 so sánh 0,15 với 0,30). Không vượt quá số mẫu sẵn có của từng loại.
    """
    n_noans_pool = sum(bool(r["is_impossible"]) for r in records)
    n_has_pool = len(records) - n_noans_pool
    n = min(n_examples, len(records))
    if unanswerable_ratio is None:
        ratio = n_noans_pool / len(records) if records else 0.0
    elif 0.0 <= unanswerable_ratio <= 1.0:
        ratio = unanswerable_ratio
    else:
        raise ValueError(f"unanswerable_ratio phải trong [0, 1] hoặc None: {unanswerable_ratio}")
    n_noans = min(round(n * ratio), n_noans_pool)
    n_has = min(n - n_noans, n_has_pool)
    return n_has, n_noans


def build_sft_split(
    records: list[dict[str, Any]],
    passages: Mapping[str, Mapping[str, Any]],
    retrieve: RetrievePids,
    format_prompt: FormatPrompt,
    *,
    n_examples: int,
    unanswerable_ratio: float | None = None,
    n_distractors_min: int = 2,
    n_distractors_max: int = 4,
    n_candidates: int = 20,
    noans_exclude_same_doc: bool = True,
    prompt_version: str = "v1",
    seed: int = 42,
    forbidden_qids: Iterable[str] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lấy mẫu `n_examples` câu hỏi từ `records` và dựng các mẫu SFT tương ứng.

    Các bước:
    1. Kiểm tra rò rỉ: không bản ghi nào có qid thuộc `forbidden_qids` (val/test).
    2. Sắp theo qid rồi xáo bằng `Random(seed)`; duyệt lần lượt, lấy đến khi đủ hạn mức từng
       loại (`compute_quotas`). Chỉ gọi retriever cho câu được chọn nên tiết kiệm thời gian.
    3. Mỗi câu: số đoạn nhiễu `k ~ U{min..max}`; lấy top-`n_candidates` của retriever rồi
       `select_distractors`. Câu không đủ `min` đoạn nhiễu hợp lệ bị bỏ qua (có đếm).
    4. RNG riêng cho từng câu, `Random(f"{seed}:{qid}")`, nên mẫu của một câu không phụ thuộc
       thứ tự duyệt (thêm/bớt câu khác không làm đổi vị trí đoạn đúng của câu này).

    Trả về (danh sách mẫu, thống kê).
    """
    if not 1 <= n_distractors_min <= n_distractors_max:
        raise ValueError("Cần 1 <= n_distractors_min <= n_distractors_max")
    check_no_leakage((r["qid"] for r in records), forbidden_qids)

    pool = sorted(records, key=lambda r: r["qid"])
    random.Random(seed).shuffle(pool)
    quota_has, quota_noans = compute_quotas(pool, n_examples, unanswerable_ratio)
    remaining = {False: quota_has, True: quota_noans}

    examples: list[dict[str, Any]] = []
    counter: Counter = Counter()
    n_distractors_hist: Counter = Counter()
    gold_position_hist: Counter = Counter()
    for rec in pool:
        if remaining[False] == 0 and remaining[True] == 0:
            break
        is_impossible = bool(rec["is_impossible"])
        if remaining[is_impossible] == 0:
            continue
        rng = random.Random(f"{seed}:{rec['qid']}")
        k = rng.randint(n_distractors_min, n_distractors_max)
        candidates = retrieve(rec["question"], n_candidates)
        exclude_doc = rec["doc_id"] if is_impossible and noans_exclude_same_doc else None
        distractors = select_distractors(
            candidates, rec["pid"], passages, answer_texts(rec), k, exclude_doc, counter
        )
        if len(distractors) < n_distractors_min:
            counter["skipped_few_distractors"] += 1
            continue
        example = build_sft_example(rec, distractors, format_prompt, rng, prompt_version)
        examples.append(example)
        remaining[is_impossible] -= 1
        n_distractors_hist[len(distractors)] += 1
        gold_position_hist[example["gold_position"]] += 1

    n_noans = sum(e["is_impossible"] for e in examples)
    stats = {
        "n_examples": len(examples),
        "n_has_ans": len(examples) - n_noans,
        "n_no_ans": n_noans,
        "no_ans_ratio": round(n_noans / len(examples), 4) if examples else 0.0,
        "quota": {"has_ans": quota_has, "no_ans": quota_noans},
        "shortfall": remaining[False] + remaining[True],
        "n_distractors": dict(sorted(n_distractors_hist.items())),
        "gold_position": dict(sorted(gold_position_hist.items())),
        **dict(sorted(counter.items())),
    }
    return examples, stats


def validate_sft_example(example: Mapping[str, Any], refusal: str = REFUSAL) -> None:
    """Kiểm tra một mẫu theo schema docs/03 §3.8; báo `ValueError` nếu sai.

    Gồm: đủ trường bắt buộc, `id == "sft_" + source_qid`, `messages` có system/user và kết thúc
    bằng assistant; câu không có đáp án trả lời đúng nguyên văn câu từ chối; câu có đáp án có
    đúng một trích dẫn `[i]` và `i == gold_position`.
    """
    missing = [k for k in _REQUIRED_KEYS if k not in example]
    if missing:
        raise ValueError(f"Mẫu SFT thiếu trường {missing}")
    if example["id"] != f"sft_{example['source_qid']}":
        raise ValueError(f"id {example['id']!r} không khớp source_qid {example['source_qid']!r}")
    messages = example["messages"]
    roles = [m["role"] for m in messages]
    if roles[0] != "system" or roles[-1] != "assistant" or "user" not in roles:
        raise ValueError(f"Thứ tự role không hợp lệ: {roles}")
    if any(r not in ("system", "user", "assistant") for r in roles):
        raise ValueError(f"Role lạ trong messages: {roles}")
    reply = messages[-1]["content"]
    if example["is_impossible"]:
        if reply != refusal:
            raise ValueError(f"Câu không có đáp án phải trả lời {refusal!r}, nhận {reply!r}")
        return
    cited = [int(i) for i in _CITATION_RE.findall(reply)]
    gold_position = example.get("gold_position")
    if cited != [gold_position]:
        raise ValueError(f"Trích dẫn {cited} không khớp gold_position {gold_position}")
