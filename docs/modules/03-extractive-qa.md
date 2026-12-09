# Module 03: Extractive QA

## 1. Mục tiêu

Đáp ứng **yêu cầu tối thiểu số 1** của đề: *fine-tune PhoBERT hoặc XLM-R cho extractive QA, đánh giá EM và F1*. Nhóm làm **cả hai** mô hình để có so sánh và phân tích. Mô hình tốt nhất còn được dùng làm **reader** trong pipeline retriever + reader (E3.8) và trong demo.

- **Đầu vào:** câu hỏi tiếng Việt và một đoạn văn ngữ cảnh.
- **Đầu ra:** một đoạn trích trong ngữ cảnh (kèm vị trí ký tự và điểm tin cậy), hoặc **rỗng** nếu ngữ cảnh không chứa đáp án (UIT-ViQuAD 2.0 có loại câu hỏi này).

## 2. Phụ trách

- **Chủ module:** TV1 · **Reviewer:** TV2 (cũng là người dự phòng)
- **Tuần:** T1 (tiền xử lý XLM-R, metric, smoke E1.0) → T2 (E1.1–E1.4, căn chỉnh PhoBERT, hậu xử lý, predictor) → T3 (ablation, phân tích lỗi)
- **Task:** T1-TV1-05…07, T2-TV1-01…06, T3-TV1-03

## 3. Cây file

```
src/viqa/qa/
├── __init__.py
├── preprocess.py        T1   feature cho XLM-R (fast tokenizer, offset_mapping)
├── phobert_align.py     T2   tách từ + căn chỉnh ký tự ↔ từ ↔ subword cho PhoBERT
├── model.py             T1   encoder + span head + loss (nhóm tự cài)
├── train.py             T1–T2 thiết lập huấn luyện, đánh giá theo epoch, lưu checkpoint
├── postprocess.py       T2   n-best, ngưỡng null, chuyển span về văn bản
├── predictor.py         T2   API suy luận cho reader pipeline và demo
└── sweep.py             T2   gộp kết quả sweep siêu tham số (E1.5, E1.6, E1.7) thành một file
configs/qa/
├── xlmr_base.yaml       T1   (E1.0, E1.1, E1.5, E1.7 dùng chung, khác nhau qua --set)
├── xlmr_large.yaml      T2   (E1.3)
├── phobert_base.yaml    T2   (E1.2, E1.6)
├── phobert_base_v1.yaml T4  (E1.8: phobert-base v1, cấu hình E1.2)
└── phobert_large.yaml   T2–T3 (E1.4, tùy chọn)
scripts/qa/
├── train_qa.py          T1
├── eval_qa.py           T1–T2
├── predict_qa.py        T2   chạy thử một (câu hỏi, đoạn văn)
└── merge_sweep.py       T2   gộp results/qa/E1.x-*.json thành results/qa/E1.x.json
notebooks/colab/run_qa.ipynb                 T1
notebooks/analysis/10_tv1_qa-error-analysis.ipynb   T3
```

Metric EM/F1 nằm ở `src/viqa/evaluation/qa_metrics.py` (cũng do TV1 viết), đặc tả ở [modules/07](07-danh-gia-va-ket-qua.md).

## 4. Kiến trúc (phần nhóm tự cài)

```mermaid
flowchart LR
  I["[CLS] câu hỏi [SEP] ngữ cảnh (cửa sổ) [SEP]"] --> E["Encoder pretrained<br/>XLM-R / PhoBERT"]
  E --> H["Hidden states H (L × d)"]
  H --> W["Linear d → 2"]
  W --> S["start_logits (L)"]
  W --> T["end_logits (L)"]
  S --> L["Loss = (CE(start) + CE(end)) / 2"]
  T --> L
```

- Encoder được nạp bằng `AutoModel` (thư viện). **Span head và loss do nhóm tự viết** trong `model.py`, không dùng `AutoModelForQuestionAnswering`. `AutoModelForQuestionAnswering` chỉ dùng trong một test để đối chiếu shape và loss.
- Câu không có đáp án: nhãn start = end = vị trí CLS (0).
- Suy luận: mỗi cửa sổ cho ra cặp logit; hậu xử lý chọn span tốt nhất và so với null score.

## 5. Đặc tả từng file

### 5.1 `preprocess.py` (XLM-R)

1. Tokenize câu hỏi và ngữ cảnh **riêng** (fast tokenizer, `return_offsets_mapping=True`), rồi **tự chia cửa sổ trượt** trên token ngữ cảnh: mỗi cửa sổ dài tối đa `max_length - len(câu hỏi) - 4`, hai cửa sổ liền nhau chồng lấn `doc_stride` (128). Ghép `<s> q </s></s> c </s>` và pad tới `max_length` (384). Lý do không dùng `return_overflowing_tokens`: với transformers 5.17 / tokenizers 0.23, cờ này chỉ trả về một phần overflow nên phần cuối đoạn dài bị mất mà không báo lỗi (có test so khớp với `tokenizer(q, c)` khi chỉ có một cửa sổ).
2. Với mỗi feature: dùng `sequence_ids` để xác định vùng ngữ cảnh. Nếu đáp án nằm **trọn** trong cửa sổ thì tìm token start/end bằng offset; nếu không, hoặc câu không có đáp án, thì gán nhãn (0, 0).
3. Khi đánh giá: giữ `example_id` và `offset_mapping`, đặt `None` cho các token không thuộc ngữ cảnh để hậu xử lý bỏ qua chúng.
4. Cắt câu hỏi quá dài (`max_question_tokens` = 64) để luôn còn chỗ cho ngữ cảnh.
- **Vào:** bản ghi theo [03 §3.1](../03-luong-du-lieu-va-giao-dien.md#31-câu-hỏi-qa-dataprocessedviquadtrainvaltestjsonl-tv1). **Ra:** `dict[str, list]` gồm các feature (đổi sang HF `Dataset` bằng `Dataset.from_dict` khi huấn luyện).

### 5.2 `phobert_align.py` (PhoBERT, khó nhất)

Tokenizer của PhoBERT là loại **chậm, không có `offset_mapping`**, và input phải **đã tách từ**. Thuật toán:

1. Tách từ ngữ cảnh và câu hỏi bằng RDRSegmenter, ví dụ `"Hà_Nội là thủ_đô ..."`. Hàm tách từ được **truyền vào** (`segment_fn`): `load_rdrsegmenter(dir)` (py_vncorenlp, cần Java; tạm đặt ở đây vì `viqa.text.segment` của TV2 chưa hỗ trợ vncorenlp) hoặc `syllable_segmenter` (không ghép từ, cho ablation E1.6 và test). Chọn qua `preprocess.segmenter` trong config. Sau đó `segment_words` tách thêm dấu câu mà RDRSegmenter để dính vào chữ (`Ý.`, `dặm.Mỗi`, `yếu-bị`), trừ dấu nằm giữa hai chữ số (`8.435.700`).
2. **Ánh xạ từ ↔ ký tự (`align_words`):** đi một lượt trên chuỗi gốc (NFC) với một con trỏ. Mỗi từ (bỏ `_`) được khớp lần lượt với các âm tiết, chỉ cho phép khoảng trắng giữa các âm tiết của một từ, để có `(start_char, end_char)` cho từng từ. So khớp sau khi **thống nhất vị trí dấu thanh** vì RDRSegmenter đổi `Cộng hòa` thành `Cộng_hoà`; phép này giữ nguyên độ dài nên offset vẫn đúng trên chuỗi gốc. Từ không khớp được thì nhận `None` (không bao giờ được chọn làm đáp án).
3. **Đáp án sang từ:** từ đầu tiên là từ có `end_char > answer_start`; từ cuối cùng là từ có `start_char < answer_end`. Nếu biên đáp án rơi **giữa một từ ghép** thì mở rộng ra biên từ và **đếm** ca "lệch biên" (đưa vào data card và Limitations).
4. **Từ sang subword:** tokenize từng từ bằng BPE của PhoBERT (subword nối tiếp có `@@`, có cache theo từ). Mỗi subword mang **offset của từ chứa nó**, nên phần còn lại dùng y nguyên code của XLM-R.
5. Ghép theo định dạng cặp kiểu RoBERTa (`<s> câu hỏi </s></s> ngữ cảnh </s>`) và chia **cửa sổ trượt** bằng `preprocess.make_windows` (dùng chung với 5.1) để tổng độ dài ≤ **256**, chồng lấn `doc_stride`. Gán nhãn bằng `preprocess.train_columns` (dùng chung với 5.1).
6. **Suy luận (chiều ngược):** span subword → span từ → `(start_char của từ đầu, end_char của từ cuối)` → cắt văn bản từ ngữ cảnh gốc. Nhờ vậy EM/F1 luôn tính trên văn bản gốc chưa tách từ.

- **Vào:** bản ghi 3.1. **Ra:** feature có **cùng định dạng** như 5.1 (`offset_mapping` là offset ký tự của từ), nên `postprocess` không cần biết model là gì. `train.make_featurizers(cfg, tokenizer)` chọn 5.1 hay 5.2 theo `model.type`.
- **Hiệu năng:** cache trong bộ nhớ theo ngữ cảnh (nhiều câu hỏi dùng chung một đoạn) và theo từ; tách từ 1.000 câu train mất khoảng 8 giây trên CPU. Chưa cache ra `data/interim/` vì một lần chạy Kaggle chỉ tách từ một lần.
- **Chất lượng căn chỉnh** (RDRSegmenter thật, 1.000 câu train): 98,95% đáp án khôi phục đúng nguyên văn, 0 đáp án bị mất. Chi tiết trong data card ([data/README.md](../../data/README.md)). Đo lại bằng `alignment_report(records, segment_fn)`.

### 5.3 `model.py`

| Thành phần | Mô tả |
|---|---|
| `SpanQAModel` | Gồm `AutoModel` (encoder), dropout, `Linear(hidden, 2)`. `forward(input_ids, attention_mask, start_positions=None, end_positions=None)` trả `start_logits`, `end_logits` và `loss` (nếu có nhãn) |
| Loss | `(CE(start_logits, start) + CE(end_logits, end)) / 2`; các token padding được mask bằng một giá trị âm lớn trước khi tính softmax |
| Tùy chọn | `gradient_checkpointing` cho bản large; `from_pretrained` và `save_pretrained` (lưu cả config của head) |

### 5.4 `train.py`

- **Vòng lặp PyTorch tự viết** (không dùng HF `Trainer`): forward → loss → `GradScaler` (fp16) → cộng dồn gradient → clip gradient (1,0) → bước optimizer → scheduler. Lý do: dễ giải thích khi vấn đáp, không phụ thuộc `datasets` và khác biệt API `Trainer` giữa transformers 4.x/5.x. Weight decay không áp cho bias và LayerNorm.
- Bản T1 (smoke E1.0) dùng helper tạm cho config/seed/JSONL/W&B (có TODO đổi sang `viqa.common`); chạy trên Kaggle bằng `notebooks/colab/run_qa.ipynb`.
- AdamW, lr theo config, warmup 10%, giảm tuyến tính, weight decay 0,01, fp16, gradient accumulation.
- Mỗi epoch: chạy hậu xử lý trên val, tính EM/F1, log W&B, **giữ checkpoint có F1 val tốt nhất** (`save_total_limit` = 2).
- Lưu vào `outputs/qa/<exp_id>/` và (tùy chọn) đẩy lên HF Hub private.

### 5.5 `postprocess.py`

1. Gom feature theo `example_id`.
2. Với mỗi feature: lấy top-`n_best` (20) chỉ số start và end; giữ các cặp hợp lệ (cả hai nằm trong ngữ cảnh, `end ≥ start`, độ dài ≤ `max_answer_tokens` = 30). Điểm = `start_logit + end_logit`.
3. Span tốt nhất của example là span có điểm lớn nhất qua mọi feature. **Null score** = min qua các feature của `start_logit[CLS] + end_logit[CLS]`.
4. `null_odds = null_score − best_score`. Nếu `null_odds > τ` thì trả `""`. τ được **tune trên val** bằng `qa_metrics.find_best_threshold`, ghi vào file kết quả và dùng nguyên cho test. Khi tune phải dùng span tốt nhất **chưa áp ngưỡng** (`tune_null_threshold` áp τ = +∞ trước khi quét), nếu không các câu HasAns đang bị trả rỗng sẽ bị tính 0 điểm và τ bị lệch. τ được lưu cạnh checkpoint trong `checkpoint-best/null_threshold.json` để `predictor` nạp lại.
5. Ghi `predictions_<split>.json`, `null_odds_<split>.json` và (tùy chọn) `nbest_<split>.jsonl` ([03 §3.6](../03-luong-du-lieu-va-giao-dien.md#36-dự-đoán-qa-outputsqaexp_id-tv1)).

### 5.6 `predictor.py`

| Thành phần | Mô tả |
|---|---|
| `QAPredictor.from_pretrained(path_or_hub_id, cfg=None, null_threshold=None, model_type=None, segment_fn=None)` | Nạp tokenizer, model, τ và loại model. Loại model tự nhận biết: tokenizer nhanh là XLM-R, ngược lại là PhoBERT (tự tách từ). τ lấy theo thứ tự: tham số → `null_threshold.json` cạnh checkpoint → 0 kèm cảnh báo. Checkpoint E1.1 trên HF chưa có file τ, nên dùng `load_null_threshold_from_results("results/qa/E1.1.json")` |
| `predict(question, context)` | Trả `{text, score, start_char, end_char, is_null, null_score, null_odds, candidates}` |
| `predict_batch(pairs)` | Chạy theo lô để nhanh hơn |
| `predict_over_passages(question, passages)` | Chạy trên từng đoạn rồi lấy span có điểm cao nhất trên mọi đoạn và trả kèm `pid`. Nếu mọi đoạn đều null thì trả rỗng (từ chối). Dùng cho `rag/reader_pipeline.py` và demo |

### 5.7 Scripts

| Script | Việc làm |
|---|---|
| `train_qa.py --config ...` | Seed → tracking → tiền xử lý (theo `model.type`) → huấn luyện → hậu xử lý trên val → ghi τ |
| `eval_qa.py --config ... --split test [--checkpoint dir\|hub_id]` | Gọi `train.run_eval`: nạp checkpoint tốt nhất → dự đoán val, tune τ → dự đoán test, áp nguyên τ → `qa_metrics.evaluate` → cập nhật `results/qa/<exp_id>.json` (giữ số huấn luyện ở `train_val_metrics`, `history`). Thêm `ci95: {"exact": [thấp, cao], "f1": [thấp, cao]}` (thang 0–100) bằng `train.bootstrap_ci95` → `stats.bootstrap_ci` (1000 lần lấy mẫu lại câu hỏi, seed config, τ cố định) |
| `predict_qa.py --checkpoint ... --question ... --context ...` | Chạy thử nhanh, in n-best |
| `merge_sweep.py --sweep-id E1.7 --param train.learning_rate <files>` | Gộp các lần chạy của một sweep (chỉ split val) thành `results/qa/E1.7.json`, chọn tốt nhất theo F1 val. Mỗi lần chạy E1.7 dùng XLM-R-base, 1 epoch, `save_checkpoint=false`, không chạy `eval_qa`. Sweep lưới truyền nhiều khóa: E1.5 `--param preprocess.max_length preprocess.doc_stride` (XLM-R-base, 1 epoch); E1.6 `--param preprocess.segmenter` (PhoBERT-base, cấu hình E1.2). Cả hai đã cài sẵn trong `RUNS`/`SWEEPS` của `run_qa.ipynb` |

## 6. Cấu hình (`configs/qa/*.yaml`)

| Khóa | XLM-R base | PhoBERT base | Ý nghĩa |
|---|---|---|---|
| `exp_id` | `E1.1` | `E1.2` | |
| `model.name` | `xlm-roberta-base` | `vinai/phobert-base-v2` | |
| `model.type` | `xlmr` | `phobert` | Chọn cách tiền xử lý |
| `data.train` / `val` / `test` | `data/processed/viquad/*.jsonl` | như bên trái | |
| `data.train_fraction` | 1.0 | 1.0 | 0,2 cho smoke E1.0 |
| `preprocess.max_length` / `doc_stride` | 384 / 128 | 256 / 128 | |
| `preprocess.max_question_tokens` | 64 | 64 | |
| `preprocess.segmenter` | — | `vncorenlp` | E1.6 tắt bằng `syllable` (không ghép từ) |
| `train.learning_rate` | 3e-5 | 3e-5 | Bản large dùng 1,5e-5 |
| `train.num_epochs` / `batch_size` / `grad_accum` | 3 / 16 / 1 | 3 / 16 / 1 | Bản large: 2 / 4 / 8 |
| `train.warmup_ratio` / `weight_decay` / `fp16` / `gradient_checkpointing` | 0.1 / 0.01 / true / false | như bên trái | Bản large bật gradient checkpointing |
| `postprocess.n_best` / `max_answer_tokens` / `null_threshold` | 20 / 30 / `auto` | như bên trái | `auto` nghĩa là tune trên val |
| `output_dir` | `outputs/qa/E1.1` | `outputs/qa/E1.2` | |
| `hub.push` / `hub.repo_id` | false / _(điền)_ | | |

## 7. Lệnh chạy dự kiến

```bash
python scripts/qa/train_qa.py --config configs/qa/xlmr_base.yaml --set exp_id=E1.0 --set data.train_fraction=0.2 --set train.num_epochs=1
python scripts/qa/train_qa.py --config configs/qa/xlmr_base.yaml
python scripts/qa/eval_qa.py  --config configs/qa/xlmr_base.yaml --split test
python scripts/qa/train_qa.py --config configs/qa/phobert_base.yaml
python scripts/qa/predict_qa.py --checkpoint outputs/qa/E1.1 --question "..." --context "..."
```

## 8. Kiểm thử

| Test | Nội dung |
|---|---|
| `test_qa_preprocess.py` | Đáp án nằm trong cửa sổ thì nhãn đúng token; câu không có đáp án và cửa sổ không chứa trọn đáp án thì nhãn CLS; số feature hợp lý khi đoạn dài |
| `test_phobert_align.py` | Round-trip ký tự → từ → subword → ký tự khôi phục đúng đáp án trên `data/samples` (bộ tách từ giả, không cần Java); ca lệch biên được đếm; dấu thanh bị đổi vị trí; dấu câu dính chữ; giới hạn 256 token |
| `test_qa_predictor.py` | Nhận biết loại model, đọc τ, τ điều khiển quyết định null, `predict_batch` khớp `predict`, `predict_over_passages` chọn đoạn điểm cao nhất hoặc từ chối; PhoBERT không cần Java |
| `test_qa_postprocess.py` | Logit đồ chơi cho ra span mong đợi; lọc `end < start` và span quá dài; τ lớn hoặc nhỏ thì kết quả rỗng/không rỗng đúng như kỳ vọng |
| `test_qa_model.py` (slow) | Shape đầu ra; loss giảm sau vài bước trên một batch nhỏ; loss khớp với `AutoModelForQuestionAnswering` khi dùng cùng trọng số head |

## 9. Lưu ý kỹ thuật

- **PhoBERT chỉ nhận 256 token**, nên số cửa sổ nhiều hơn so với XLM-R. Kiểm tra tỉ lệ đoạn dài ở data card để chọn stride.
- `doc_stride` phải nhỏ hơn `max_length` trừ độ dài câu hỏi và các token đặc biệt.
- XLM-R có vocab khoảng 250k token nên phần embedding chiếm nhiều bộ nhớ. Bản large trên T4 cần batch nhỏ cộng gradient accumulation và gradient checkpointing.
- Khi dùng fp16, `Trainer` tự áp dụng loss scaling. Nếu loss thành `nan` thì giảm lr hoặc kiểm tra nhãn ngoài phạm vi.
- Phải dùng **cùng** `normalize_for_match` khi đánh giá ở mọi nơi (QA, RAG, demo).
- Không tune τ trên test.

## 10. Phân tích (T3)

- **E1.5 / E1.6 / E1.7:** ablation `max_length`/stride, có/không tách từ, learning rate.
- **Lỗi:** F1 theo loại câu hỏi (ai, khi nào, ở đâu, bao nhiêu, tại sao, như thế nào, gì), theo độ dài đáp án và độ dài ngữ cảnh; ma trận nhầm lẫn HasAns/NoAns (trả rỗng sai, trả lời bừa); 10 ví dụ lỗi tiêu biểu kèm giải thích.

## 11. Definition of Done

- [ ] E1.1 và E1.2 có EM/F1 (tổng, HasAns, NoAns) trên test, có τ, có CI (T2).
- [ ] Checkpoint tốt nhất đã lên HF Hub và có link trong sổ thí nghiệm (T2).
- [ ] `QAPredictor` được reader pipeline và demo dùng (T2).
- [ ] Ablation và phân tích lỗi có hình và ví dụ (T3). Test xanh.

## 12. Câu hỏi vấn đáp liên quan

Xem [07 §4](../07-on-tap-van-dap.md#4-tv1-extractive-qa-và-lora): span head, loss, cửa sổ trượt, ngưỡng null, n-best, căn chỉnh PhoBERT, so sánh XLM-R với PhoBERT.
