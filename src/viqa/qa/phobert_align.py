"""Tiền xử lý Extractive QA cho PhoBERT: tách từ + căn chỉnh ký tự ↔ từ ↔ subword.

Task: T2-TV1-03 (TV1). Đặc tả: docs/modules/03-extractive-qa.md §5.2.

Vì sao PhoBERT cần file riêng?
    - PhoBERT được pretrain trên văn bản **đã tách từ** bằng RDRSegmenter (VnCoreNLP): âm tiết
      của một từ nối bằng `_`, vd. "Hà_Nội là thủ_đô". Đưa văn bản chưa tách từ vào thì phân
      bố token khác lúc pretrain và kết quả kém hơn (ablation E1.6).
    - Tokenizer của PhoBERT là loại chậm (BPE, subword nối tiếp có `@@`), **không có
      `offset_mapping`**. Ta phải tự biết mỗi subword ứng với đoạn ký tự nào trong ngữ cảnh gốc.

Chuỗi căn chỉnh (cho ngữ cảnh):
    văn bản gốc ──tách từ──► từ ──`align_words`──► (start_char, end_char) của từng từ
                            từ ──tokenize từng từ──► subword (mọi subword mang offset của từ)
    Sau đó dùng lại đúng các bước của XLM-R (`preprocess.make_windows`, `train_columns`,
    `eval_columns`): offset của subword chính là offset của từ chứa nó. Vì vậy:
    - Gán nhãn: `char_span_to_token_span` chọn subword đầu của từ chứa ký tự đầu đáp án và
      subword cuối của từ chứa ký tự cuối. Biên đáp án rơi GIỮA một từ ghép → span được mở rộng
      ra biên từ ("lệch biên"; đếm bằng `alignment_report`).
    - Suy luận: `postprocess` cắt `context[start_char của từ đầu : end_char của từ cuối]`, nên
      EM/F1 luôn tính trên văn bản gốc chưa tách từ (không có `_`).

Hàm tách từ được truyền vào (`segment_fn: str -> str`) thay vì gọi cố định, để test chạy được
mà không cần Java, và để ablation E1.6 dùng `segmenter: syllable` (không ghép từ).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from viqa.evaluation.qa_metrics import _normalize_tone_syllable, normalize_answer
from viqa.qa.preprocess import (
    _first_answer,
    check_window_params,
    eval_columns,
    make_windows,
    train_columns,
)

SegmentFn = Callable[[str], str]
_PUNCT = re.compile(r"([^\w\s])")  # một ký tự không phải chữ/số/_ và không phải khoảng trắng
_WORD = re.compile(r"[^\W_]+")  # một dãy chữ/số liên tiếp (không gồm `_`), tức một âm tiết
MAX_SKIP_CHARS = 50  # số ký tự tối đa được bỏ qua khi một từ không khớp ngay tại con trỏ


# ---------------------------------------------------------------- căn chỉnh từ ↔ ký tự
def align_words(
    text: str, words: list[str], max_skip: int = MAX_SKIP_CHARS
) -> list[tuple[int, int] | None]:
    """Tìm đoạn ký tự `[start, end)` trong `text` cho từng từ đã tách (`_` nối âm tiết).

    Đi một lượt từ trái sang phải với một con trỏ. Mỗi từ được tách lại thành âm tiết; âm tiết
    đầu được tìm trong `max_skip` ký tự kể từ con trỏ (cho phép bỏ qua khoảng trắng hoặc vài ký
    tự mà bộ tách từ đã bỏ/đổi), các âm tiết sau chỉ được cách nhau bởi khoảng trắng. Từ không
    khớp được trả `None` (subword của nó sẽ không bao giờ được chọn làm đáp án) và con trỏ giữ
    nguyên để các từ sau vẫn căn được.

    So khớp trên bản đã **thống nhất vị trí dấu thanh** của cả văn bản lẫn từ: RDRSegmenter tự
    đổi "Cộng hòa" thành "Cộng_hoà", nếu so nguyên văn thì những từ này không căn được (đo trên
    1.000 câu train: 798 từ lệch, 1,3% đáp án bị mất). Phép chuẩn hóa này giữ nguyên số ký tự
    NFC của mỗi âm tiết nên offset tìm được vẫn đúng trên văn bản gốc.
    """
    text = _tone_normalized(text)
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for word in words:
        span = _match_word(text, _tone_normalized(word), cursor, max_skip)
        spans.append(span)
        if span is not None:
            cursor = span[1]
    return spans


def _tone_normalized(text: str) -> str:
    """Đưa dấu thanh của mọi âm tiết về một kiểu ("hoà" → "hòa"), GIỮ NGUYÊN độ dài chuỗi.

    Chỉ thay một âm tiết khi bản chuẩn hóa có cùng số ký tự, nên vị trí ký tự của văn bản đã
    chuẩn hóa trùng với văn bản gốc.
    Không dùng `viqa.text.normalize` (TV2): `normalize_unicode` gộp khoảng trắng (đổi độ dài
    chuỗi) và `normalize_tone` sửa nhầm âm tiết có phụ âm cuối ("hoàng" → "hòang").
    """

    def fix(m: re.Match[str]) -> str:
        syl = m.group()
        new = _normalize_tone_syllable(syl)
        return new if len(new) == len(syl) else syl

    return _WORD.sub(fix, text)


def _match_word(text: str, word: str, pos: int, max_skip: int) -> tuple[int, int] | None:
    """Khớp một từ bắt đầu từ `pos`; trả `(start, end)` hoặc None."""
    if "_" in word:  # Văn bản gốc có sẵn dấu `_` (hiếm): thử khớp nguyên từ trước.
        j = text.find(word, pos, pos + max_skip + len(word))
        if j != -1:
            return j, j + len(word)
    syllables = word.replace("_", " ").split() or [word]
    j = text.find(syllables[0], pos, pos + max_skip + len(syllables[0]))
    if j == -1:
        return None
    start, end = j, j + len(syllables[0])
    for syl in syllables[1:]:
        k = end
        while k < len(text) and text[k].isspace():
            k += 1
        if k == end or not text.startswith(syl, k):  # phải có khoảng trắng rồi đến âm tiết
            return None
        end = k + len(syl)
    return start, end


def segment_words(text: str, segment_fn: SegmentFn) -> list[str]:
    """Tách từ rồi tách thêm dấu câu còn dính vào chữ (giữ nguyên dấu câu nằm giữa hai chữ số).

    RDRSegmenter để nguyên các token như "Ý." (coi như viết tắt), "dặm.Mỗi" (thiếu khoảng trắng
    sau dấu chấm) hay "yếu-bị". Nếu giữ nguyên, đáp án "Ý" chỉ có thể trả thành "Ý." hoặc đáp án
    "30 dặm" thành "30 dặm.Mỗi". Ta tách dấu câu ra token riêng, trừ khi nó nằm giữa hai chữ số
    ("8.435.700", "9,5") để không phá số. `_` (nối âm tiết) không phải dấu câu ở đây.
    """
    if not text.strip():
        return []
    return [piece for word in segment_fn(text).split() for piece in _split_glued_punct(word)]


def _split_glued_punct(word: str) -> list[str]:
    pieces: list[str] = []
    cur = ""
    for i, ch in enumerate(word):
        is_punct = not ch.isalnum() and ch != "_"
        between_digits = 0 < i < len(word) - 1 and word[i - 1].isdigit() and word[i + 1].isdigit()
        if is_punct and not between_digits:
            if cur:
                pieces.append(cur)
            pieces.append(ch)
            cur = ""
        else:
            cur += ch
    if cur:
        pieces.append(cur)
    return pieces


# ---------------------------------------------------------------- từ → subword
class _PhobertEncoder:
    """Tách từ + tokenize có cache (một ngữ cảnh ViQuAD được dùng lại cho nhiều câu hỏi)."""

    def __init__(self, tokenizer: Any, segment_fn: SegmentFn) -> None:
        self.tokenizer = tokenizer
        self.segment_fn = segment_fn
        self._pieces: dict[str, list[int]] = {}
        self._contexts: dict[str, tuple[list[int], list[tuple[int, int] | None], int, int]] = {}

    def words(self, text: str) -> list[str]:
        return segment_words(text, self.segment_fn)

    def pieces(self, word: str) -> list[int]:
        """id subword của một từ. BPE của PhoBERT xử lý từng từ (tách theo khoảng trắng) độc
        lập, nên tokenize riêng từng từ cho cùng kết quả với tokenize cả câu."""
        if word not in self._pieces:
            toks = self.tokenizer.tokenize(word)
            self._pieces[word] = self.tokenizer.convert_tokens_to_ids(toks)
        return self._pieces[word]

    def question_ids(self, question: str) -> list[int]:
        return [i for w in self.words(question.strip()) for i in self.pieces(w)]

    def context(self, context: str) -> tuple[list[int], list[tuple[int, int] | None], int, int]:
        """Trả (id subword, offset ký tự của từng subword, số từ, số từ không căn được)."""
        if context not in self._contexts:
            words = self.words(context)
            spans = align_words(context, words)
            ids: list[int] = []
            offsets: list[tuple[int, int] | None] = []
            for word, span in zip(words, spans, strict=True):
                for piece in self.pieces(word):
                    ids.append(piece)
                    offsets.append(span)
            n_unaligned = sum(span is None for span in spans)
            self._contexts[context] = (ids, offsets, len(words), n_unaligned)
        return self._contexts[context]


def build_phobert_features(
    examples: list[dict],
    tokenizer: Any,
    segment_fn: SegmentFn,
    max_length: int = 256,
    doc_stride: int = 128,
    max_question_tokens: int = 64,
) -> list[dict]:
    """Giống `preprocess.build_features` nhưng cho PhoBERT (cùng định dạng feature đầu ra).

    PhoBERT nhận tối đa 256 token (max_position_embeddings = 258, trừ 2 vị trí dự phòng).
    """
    if max_length > 256:
        raise ValueError(f"PhoBERT chỉ nhận tối đa 256 token, nhận được max_length={max_length}.")
    check_window_params(tokenizer, max_length, doc_stride, max_question_tokens)
    enc = _PhobertEncoder(tokenizer, segment_fn)
    features = []
    for ex_idx, ex in enumerate(examples):
        q_ids = enc.question_ids(ex["question"])[:max_question_tokens]
        c_ids, c_offsets, _, _ = enc.context(ex["context"])
        features.extend(
            make_windows(tokenizer, ex_idx, q_ids, c_ids, c_offsets, max_length, doc_stride)
        )
    return features


def prepare_train_features(
    examples: list[dict], tokenizer: Any, segment_fn: SegmentFn, max_length: int = 256,
    doc_stride: int = 128, max_question_tokens: int = 64,
) -> dict[str, list]:
    """Feature huấn luyện cho PhoBERT (cùng cột với `preprocess.prepare_train_features`)."""
    feats = build_phobert_features(examples, tokenizer, segment_fn, max_length, doc_stride,
                                   max_question_tokens)
    return train_columns(examples, feats)


def prepare_eval_features(
    examples: list[dict], tokenizer: Any, segment_fn: SegmentFn, max_length: int = 256,
    doc_stride: int = 128, max_question_tokens: int = 64,
) -> dict[str, list]:
    """Feature đánh giá cho PhoBERT (cùng cột với `preprocess.prepare_eval_features`)."""
    feats = build_phobert_features(examples, tokenizer, segment_fn, max_length, doc_stride,
                                   max_question_tokens)
    return eval_columns(examples, feats)


# ---------------------------------------------------------------- thống kê cho data card
def alignment_report(
    examples: list[dict], segment_fn: SegmentFn, max_mismatch_examples: int = 20
) -> dict[str, Any]:
    """Đo chất lượng căn chỉnh đáp án ở mức từ (round-trip ký tự → từ → ký tự).

    Với mỗi câu có đáp án: lấy các từ (đã căn) phủ đáp án, rồi cắt lại văn bản gốc theo biên
    của các từ đó. Phân loại:
    - `exact`: khôi phục đúng nguyên văn đáp án;
    - `expanded` ("lệch biên"): biên đáp án nằm giữa một từ ghép nên văn bản khôi phục rộng hơn
      (vẫn chứa đáp án); mô hình PhoBERT không thể trả đúng nguyên văn những câu này;
    - `lost`: không có từ đã căn nào phủ đáp án (lỗi căn chỉnh thật).
    `exact_rate` đo khớp nguyên văn; `em_match_rate` đo khớp sau chuẩn hóa của EM (bỏ dấu câu,
    lowercase...), tức tỉ lệ đáp án mà PhoBERT về lý thuyết vẫn đạt EM = 1.
    Không cần tokenizer: subword luôn mang offset của từ nên kết quả ở mức subword giống mức từ.
    """
    counts = {"n_answers": 0, "exact": 0, "expanded": 0, "lost": 0, "em_match": 0,
              "n_words": 0, "n_unaligned_words": 0}
    mismatches: list[dict[str, str]] = []
    aligned: dict[str, list[tuple[int, int] | None]] = {}
    for ex in examples:
        ctx = ex["context"]
        if ctx not in aligned:
            words = segment_words(ctx, segment_fn)
            aligned[ctx] = align_words(ctx, words)
            counts["n_words"] += len(words)
            counts["n_unaligned_words"] += sum(s is None for s in aligned[ctx])
        answer = _first_answer(ex)
        if answer is None:
            continue
        text, start = answer
        end = start + len(text)
        counts["n_answers"] += 1
        spans = [s for s in aligned[ctx] if s is not None]
        first = next((s for s in spans if s[1] > start), None)
        last = next((s for s in reversed(spans) if s[0] < end), None)
        if first is None or last is None or first[0] > last[0] or first[0] > start \
                or last[1] < end:
            kind, recovered = "lost", ""
        else:
            recovered = ctx[first[0] : last[1]]
            kind = "exact" if recovered == text else "expanded"
        counts[kind] += 1
        if kind != "lost" and normalize_answer(recovered) == normalize_answer(text):
            counts["em_match"] += 1
        if kind != "exact" and len(mismatches) < max_mismatch_examples:
            mismatches.append({"qid": ex["qid"], "kind": kind, "answer": text,
                               "recovered": recovered})
    n = max(counts["n_answers"], 1)
    return {**counts, "exact_rate": round(100.0 * counts["exact"] / n, 2),
            "em_match_rate": round(100.0 * counts["em_match"] / n, 2),
            "mismatch_examples": mismatches}


# ---------------------------------------------------------------- bộ tách từ
def syllable_segmenter(text: str) -> str:
    """Không ghép từ: tách dấu câu khỏi chữ, mỗi âm tiết là một "từ". Dùng cho ablation E1.6.

    Phải tách dấu câu (như RDRSegmenter) chứ không chỉ cắt theo khoảng trắng: nếu không, "944."
    hay "oxit," là một từ và đáp án "944" bị mở rộng thành "944." (trên data/samples chỉ còn
    khoảng 62% đáp án khôi phục đúng). Khi đó E1.6 sẽ đo lẫn ảnh hưởng của dấu câu thay vì chỉ
    ảnh hưởng của việc ghép âm tiết thành từ.
    """
    return " ".join(_PUNCT.sub(r" \1 ", text).split())


def load_rdrsegmenter(save_dir: str | Path, max_heap_size: str = "-Xmx2g") -> SegmentFn:
    """Khởi tạo RDRSegmenter (VnCoreNLP, cần Java và gói `py_vncorenlp`) và trả hàm tách từ.

    Tải model về `save_dir` nếu chưa có (cần `wget`, có sẵn trên Kaggle/Colab). Lưu ý:
    `py_vncorenlp.VnCoreNLP` tự `os.chdir` sang `save_dir` khi khởi tạo, nên ta trả lại thư
    mục làm việc cũ ngay sau đó (nếu không, mọi đường dẫn tương đối phía sau sẽ sai).

    TODO(TV1): chuyển sang `viqa.text.segment(..., "vncorenlp")` khi TV2 hỗ trợ backend này.
    Kiểm tra 04/12/2026: `viqa.text.segment` vẫn ném `RuntimeError` với "vncorenlp" (chỉ có
    pyvi, underthesea). Để thay được, backend đó cần: khởi tạo `py_vncorenlp` một lần với
    `save_dir`/`max_heap_size`, tự tải model, khôi phục `os.getcwd()` sau `os.chdir`, và nối
    các câu của `word_segment` bằng khoảng trắng như hàm dưới đây.
    """
    import py_vncorenlp

    save_dir = Path(save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    try:
        if not (save_dir / "VnCoreNLP-1.2.jar").exists():
            py_vncorenlp.download_model(save_dir=str(save_dir))
        model = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(save_dir),
                                       max_heap_size=max_heap_size)
    finally:
        os.chdir(cwd)

    def segment(text: str) -> str:
        # word_segment trả danh sách câu; nối lại bằng khoảng trắng (align_words bỏ qua nó).
        return " ".join(model.word_segment(text)) if text.strip() else ""

    return segment
