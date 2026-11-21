# Dữ liệu SFT v1 cho QLoRA (T2-TV1-07, E5.1)

- **Ngày chạy:** 21/11/2026 (CPU, máy cá nhân, khoảng 3 phút cho 8000 + 500 mẫu).
- **Code:** nhánh `tv1/qa-xlmr-full` @ `3a16800` (working tree: `src/viqa/lora/`,
  `scripts/lora/build_sft_data.py`, `configs/lora/sft_data.yaml`, `src/viqa/qa/`,
  `src/viqa/evaluation/qa_metrics.py`, `src/viqa/data/viquad.py`), ghép với các module TV2/TV3
  (`viqa.common`, `viqa.retrieval.bm25`, `viqa.generation.prompts`, `configs/base.yaml`,
  `configs/retrieval/bm25_syllable.yaml`) lấy từ `origin/tv2/bm25-inverted-index` @ `45748b5`.
  Chạy trong một bản sao ngoài repo (`git archive`), **không merge**.
- **Lệnh:**

  ```bash
  PYTHONIOENCODING=utf-8 python scripts/lora/build_sft_data.py --config configs/lora/sft_data.yaml
  ```

- **Đầu ra (không commit, gitignore):** `data/processed/sft/{train.jsonl, val.jsonl,
  train_stats.json, train_config.yaml}`.

## 1. Thống kê dữ liệu

Kho đoạn để lấy nhiễu: 3588 đoạn, chỉ từ split train ViQuAD (BM25 `bm25_syllable`, k1=1.5, b=0.75).
Pool câu hỏi: 23514 (SFT-train) / 1418 (SFT-val), tách theo title (118 bài / 6 bài, không trùng bài).

| | train | val |
|---|---:|---:|
| Số mẫu | 8000 | 500 |
| Có đáp án / không có đáp án | 5428 / 2572 | 324 / 176 |
| Tỉ lệ NoAns | 32,15% | 35,2% |
| Số đoạn nhiễu 2 / 3 / 4 | 2673 / 2620 / 2707 | 141 / 177 / 182 |
| `gold_position` 1 / 2 / 3 / 4 / 5 | 2051 / 2111 / 2078 / 1246 / 514 | 119 / 125 / 125 / 91 / 40 |
| Câu bị bỏ (không đủ 2 nhiễu hợp lệ) | 63 | 16 |
| Ứng viên nhiễu bị loại vì chứa đáp án | 1146 | 48 |
| Ứng viên nhiễu bị loại vì cùng bài (câu NoAns) | 7502 | 855 |
| Thiếu hụt so với hạn mức (`shortfall`) | 0 | 0 |

`gold_position` không đều (vị trí 4, 5 ít hơn) vì chỉ có 4 hoặc 5 đoạn khi số nhiễu là 3 hoặc 4.

## 2. Kiểm tra

| Kiểm tra | Kết quả |
|---|---|
| `source_qid` của SFT nằm trong val/test ViQuAD (3522 + 3814 qid) | 0 / 8500 |
| Đoạn văn chỉ có ở val/test (1070 đoạn) xuất hiện trong prompt | 0 |
| Bài viết trùng giữa SFT-train và SFT-val | 0 |
| Câu có đáp án: mọi `[i]` trong câu trả lời bằng `gold_position` | 5752 / 5752 đúng |
| Câu NoAns: câu trả lời đúng nguyên văn "Không tìm thấy thông tin trong tài liệu." | 2748 / 2748 đúng |
| Đoạn ở vị trí `gold_position` đúng là `context` gốc của câu hỏi | 8500 / 8500 đúng |
| `is_impossible` khớp với ViQuAD gốc; `id` không trùng | đúng |

(Script kiểm tra viết riêng, chạy ngoài repo; ngoài ra script dựng dữ liệu tự gọi
`check_no_leakage` và `validate_sft_example` cho mọi mẫu.)

## 3. Độ dài token

Tokenizer: **`Qwen/Qwen2.5-1.5B-Instruct`** (tải được trực tiếp, `Qwen2Tokenizer`). Đếm bằng
`apply_chat_template(messages, tokenize=True)` trên **toàn bộ hội thoại** (system + few-shot nếu có
+ user + assistant), không có `add_generation_prompt`.

Biến thể: dựng lại bằng chính script với `--set data.n_train=1000 --set data.n_val=20
--set data.few_shot=<true|false> --set data.n_distractors_max=<2|3|4>` (min vẫn là 2), seed 42,
ghi ra thư mục tạm ngoài repo. Cả 6 biến thể dùng cùng seed và cùng hạn mức (679 có đáp án /
321 NoAns, 11 câu bị bỏ vì thiếu nhiễu).

| Dữ liệu | n | p50 | p90 | p95 | p99 | max | > 1024 | > 1536 | > 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **train v1** (few_shot=false, nhiễu 2–4) | 8000 | 1237 | 1664 | 1785 | 2083 | 3747 | 75,6% | 18,2% | 1,3% |
| **val v1** (few_shot=false, nhiễu 2–4) | 500 | 1246 | 1609 | 1733 | 1909 | 2102 | 80,0% | 15,0% | 0,2% |
| few_shot=false, nhiễu 2–2 | 1000 | 959 | 1208 | 1301 | 1544 | 3191 | 34,2% | 1,1% | 0,2% |
| few_shot=false, nhiễu 2–3 | 1000 | 1090 | 1431 | 1553 | 1799 | 3191 | 61,2% | 5,4% | 0,3% |
| few_shot=false, nhiễu 2–4 | 1000 | 1232 | 1641 | 1765 | 2072 | 3747 | 73,8% | 17,1% | 1,3% |
| few_shot=true, nhiễu 2–2 | 1000 | 1153 | 1402 | 1495 | 1738 | 3385 | 84,0% | 3,7% | 0,2% |
| few_shot=true, nhiễu 2–3 | 1000 | 1284 | 1625 | 1747 | 1993 | 3385 | 90,7% | 17,7% | 0,8% |
| few_shot=true, nhiễu 2–4 | 1000 | 1426 | 1835 | 1959 | 2266 | 3941 | 93,1% | 37,1% | 2,7% |

Few-shot làm tăng khoảng 190 token ở trung vị (thấp hơn mức ~250 ghi trong docs/modules/06 §4).
Mỗi đoạn nhiễu thêm khoảng 130–140 token ở trung vị.

## 4. Khuyến nghị (để nhóm quyết định)

- Với cấu hình hiện tại (few_shot=false, nhiễu 2–4): `max_seq_len=1024` thì 75,6% mẫu train
  vượt; `1536` thì 18,2% vượt; `2048` thì 1,3% vượt (khoảng 100/8000 mẫu).
- Nếu giữ `max_seq_len=1024`, ngay cả biến thể ngắn nhất (few_shot=false, nhiễu 2–2) vẫn có
  34,2% mẫu vượt.
- Ở `max_seq_len=1536`, biến thể few_shot=false với nhiễu tối đa 2 hoặc 3 có 1,1% hoặc 5,4% vượt.
- Docs/modules/06 §4 yêu cầu không để cắt mất câu hỏi/câu trả lời (chúng nằm cuối chuỗi). Các mẫu
  vượt ngưỡng đã chọn có thể bị loại hoặc bớt đoạn nhiễu thay vì truncate; số mẫu ảnh hưởng là
  các tỉ lệ ở bảng trên.
- Độ dài lúc suy luận (đánh giá adapter với top-k đoạn retriever) cũng cần nằm trong ngưỡng này;
  chưa đo trong lần chạy này.
