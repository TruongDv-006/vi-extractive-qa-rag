# Module 05: Sinh câu trả lời và pipeline RAG

## 1. Mục tiêu

- **Yêu cầu tối thiểu:** *xây hệ thống RAG gồm retriever (BM25 và dense embedding) và một LLM mã nguồn mở*. Đầu ra là *câu trả lời được sinh ra kèm tài liệu nguồn được truy hồi*.
- **Thí nghiệm:** closed-book, RAG với BM25, dense, hybrid, oracle, ablation top-k (E3.1–E3.7); retriever + extractive reader (E3.8); RAG trên kho quy chế (E6.2).
- Sinh output chuẩn để đánh giá ảo giác (E4) và để demo dùng.

## 2. Phụ trách

- **Chủ module:** TV3 (`generation/`, `rag/pipeline.py`, scripts) · TV1 (`rag/reader_pipeline.py`) · **Reviewer:** TV1
- **Tuần:** T1 (smoke test LLM, prompt v0, `llm.py`, closed-book) → T2 (pipeline v1, prompt v1, scripts, ma trận RAG) → T3 (đánh giá LoRA cùng TV1, E6.2)
- **Task:** T1-TV3-01, 03, 04 · T2-TV3-01…04 · T2-ALL-03 · T3-TV3-03

## 3. Cây file

```
src/viqa/generation/
├── __init__.py
├── llm.py                 T1   nạp LLM (fp16 / 4-bit, adapter), sinh theo batch bằng greedy
├── prompts.py             T1–T2 template có version (v0, v1, ...)
└── postprocess.py         T2   tách câu trả lời, trích [i] → pid, nhận diện từ chối
src/viqa/rag/
├── __init__.py
├── pipeline.py            T2·TV3  closed_book / rag / oracle, chạy theo lô, chạy tiếp được
└── reader_pipeline.py     T2·TV1  retriever → QAPredictor.predict_over_passages
configs/rag/
├── closed_book.yaml  rag_bm25.yaml  rag_dense.yaml  rag_hybrid.yaml  rag_oracle.yaml
├── reader_hybrid.yaml (TV1)  rag_hybrid_lora.yaml (TV1+TV3)  rag_quyche.yaml
└── subsets/test1000_qids.txt
scripts/rag/
├── run_rag.py             T2   (cờ --make-subset để tạo test1000 một lần)
├── eval_rag.py            T2
├── run_reader.py          T2·TV1  retriever + extractive reader (E3.8), đánh giá bằng eval_rag.py
└── sample_for_annotation.py  T2–T3
results/rag/llm_smoke_test.md   T1
notebooks/colab/run_rag.ipynb   T2
notebooks/analysis/30_tv3_rag-hallucination.ipynb   T3
```

## 4. Chọn LLM (T1-TV3-01)

| Ứng viên | Chạy trên T4 | VRAM ước tính | Ghi chú |
|---|---|---|---|
| `Qwen/Qwen2.5-3B-Instruct` | fp16 | khoảng 7 GB | Đa ngữ, có tiếng Việt, nhanh, dễ dùng |
| `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 | khoảng 5–6 GB | Chất lượng tốt hơn, chậm hơn |
| `Viet-Mistral/Vistral-7B-Chat` | 4-bit NF4 | khoảng 5 GB | Chuyên tiếng Việt, có chat template riêng |
| `SeaLLMs/SeaLLMs-v3-7B-Chat` | 4-bit NF4 | khoảng 5–6 GB | Hướng tới các ngôn ngữ Đông Nam Á |
| `Qwen/Qwen2.5-1.5B-Instruct` | fp16 | khoảng 4 GB | **Mô hình nền cho LoRA** (E5.1) |

Tiêu chí, chấm trên 20 prompt và ghi vào `results/rag/llm_smoke_test.md`: (1) tiếng Việt tự nhiên (1–5); (2) chỉ dựa trên ngữ cảnh (1–5); (3) từ chối đúng (x/5); (4) trả lời ngắn và đúng định dạng `[i]`; (5) VRAM và token/giây. Có thể thử mô hình mới hơn (Qwen3, Gemma 3) nếu chạy được trên T4 và license cho phép.

**Quyết định (sau smoke test T1-TV3-01):** LLM chính: `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) · LLM dự phòng: `Qwen/Qwen2.5-3B-Instruct` (fp16) · Lý do: Qwen-7B 4-bit đạt 10/10 trích nguồn đúng [i] và 5/5 từ chối chuẩn khi context không có thông tin, VRAM chỉ 2.65 GB. Qwen-3B tốc độ cao (14.32 t/s) làm fallback. Chi tiết xem tại `results/rag/llm_smoke_test.md`.

## 5. Đặc tả từng file

### 5.1 `generation/llm.py`

| Thành phần | Mô tả |
|---|---|
| `LLMGenerator(model_id, quantization, adapter, gen_cfg)` | `quantization` là `none` (fp16), `4bit` (NF4, compute fp16) hoặc `8bit`; `device_map="auto"`; `attn_implementation="sdpa"`; có thể nạp **LoRA adapter** (PEFT) lên mô hình nền |
| `generate(batch_messages)` | `apply_chat_template(..., add_generation_prompt=True)`; tokenizer đặt **padding trái**, nếu thiếu `pad_token` thì dùng `eos`; `do_sample=False`, `max_new_tokens` = 128; dừng ở chuỗi dừng (vd. `"\nCâu hỏi:"`); trả `{text, n_in, n_out, ms}` cho từng mẫu |
| `warmup()` | Chạy một prompt ngắn trước khi đo độ trễ |
| Xử lý OOM | Bắt lỗi hết bộ nhớ CUDA, giảm `batch_size` một nửa rồi chạy lại |

### 5.2 `generation/prompts.py`

- `build_prompt(question, passages, version, mode)` trả về `messages` (system + user, tùy chọn có few-shot). **Mọi thay đổi prompt đều tạo version mới** và được ghi vào bảng 5.2b.
- Đoạn văn đánh số `[1]…[k]` theo thứ tự retriever trả về (đoạn liên quan nhất đặt đầu, xem hiện tượng "lost in the middle"), mỗi đoạn có tiêu đề trong ngoặc.

**5.2a Nội dung prompt v0/v1 (dự kiến):**

> **System (RAG):** Bạn là trợ lý hỏi đáp tiếng Việt. Chỉ sử dụng thông tin trong các đoạn tài liệu được cung cấp để trả lời. Trả lời ngắn gọn nhất có thể (một cụm từ hoặc một câu). Sau câu trả lời, ghi số thứ tự đoạn đã dùng trong ngoặc vuông, ví dụ [2]. Nếu các đoạn tài liệu không chứa thông tin để trả lời, chỉ trả lời đúng một câu: "Không tìm thấy thông tin trong tài liệu."
>
> **User:** `Tài liệu:` · `[1] (Tiêu đề) nội dung…` · `[2] (Tiêu đề) nội dung…` · `Câu hỏi: …` · `Trả lời:`
>
> **System (closed-book):** Bạn là trợ lý hỏi đáp tiếng Việt. Trả lời ngắn gọn câu hỏi sau (một cụm từ hoặc một câu). Nếu không biết chắc, chỉ trả lời: "Tôi không biết."

**5.2b Lịch sử version:**

| Version | Thay đổi | Chọn dựa trên | Ngày |
|---|---|---|---|
| v0 | Zero-shot, câu từ chối chuẩn | — (smoke test) | 14/11/2026 (T1) |
| v1 | Thêm 2 ví dụ few-shot (một có trích dẫn, một từ chối); chuẩn hóa định dạng `[i]` | Tự soạn mẫu (không dùng test) | 19/11/2026 (T2) |

Ví dụ few-shot do nhóm tự viết (hoặc lấy từ train). **Không lấy từ test.**

### 5.3 `generation/postprocess.py`

`parse_output(raw, passages)` trả `{answer, abstained, cited_pids}`:
1. Strip; bỏ tiền tố "Trả lời:"; cắt tại dòng trống đầu tiên hoặc tại chỗ mô hình bắt đầu lặp lại "Câu hỏi:".
2. Tìm mọi `[i]` bằng regex, ánh xạ sang `pid` (bỏ qua chỉ số ngoài khoảng 1..k), giữ thứ tự và bỏ trùng.
3. `answer` = phần văn bản sau khi xóa ký hiệu `[i]`, strip dấu câu ở hai đầu.
4. **Nhận diện từ chối:** sau `normalize_for_match`, nếu chứa một trong các mẫu "không tìm thấy thông tin", "không có thông tin", "tôi không biết", "không được đề cập" thì `abstained = true` và `answer = ""`.

### 5.4 `rag/pipeline.py`

| Thành phần | Mô tả |
|---|---|
| `RAGPipeline(retriever, generator, prompt_version, top_k, mode, corpus)` | `mode = closed_book`: không truy hồi. `rag`: truy hồi top-k qua `build_retriever`. `oracle`: dùng đúng các đoạn trong qrels (`gold_pids`, bỏ qua `top_k`) |
| `answer(question, qid, gold_pids)` | Truy hồi → `build_prompt` → `generate` → `parse_output` → bản ghi theo [03 §3.7](../03-luong-du-lieu-va-giao-dien.md#37-output-rag-outputsragexp_idsplitjsonl-tv3), có đo `latency_ms` riêng cho phần truy hồi và phần sinh |
| `run(questions, out_path, batch_size)` | Đọc file output nếu đã có rồi **bỏ qua qid đã xong** (chạy tiếp được khi Kaggle ngắt phiên); xử lý theo lô; ghi bằng `append_jsonl`; log tiến độ |

Với câu không có đáp án ở chế độ oracle, đoạn đúng **có liên quan nhưng không đủ** thông tin. Đây là phép thử khả năng từ chối.

### 5.5 `rag/reader_pipeline.py` (TV1)

- `ReaderPipeline(retriever, qa_predictor, corpus, top_k, reader_name, retriever_name)`: truy hồi top-k (`batch_search`/`search` của `Retriever`) → lấy `text` theo `pid` từ `corpus` (giống `RAGPipeline.get_passage`) → `QAPredictor.predict_over_passages` → bản ghi 3.7 với `mode = "reader"`, `generator = "reader:<reader_name>"` (exp_id của model QA, vd. `reader:E1.3`), `cited_pids = [pid của span tốt nhất]` (`[]` khi từ chối), `abstained = true` nếu mọi đoạn đều null.
- Khi từ chối, `answer = ""` (không ghi câu từ chối chuẩn), khớp `parse_output` của TV3 và cách `rag_metrics` chấm câu NoAns (so với gold rỗng). Demo hiển thị câu từ chối chuẩn dựa vào cờ `abstained`.
- `prompt_version = "none"` (reader không có prompt). `raw_output` là span thô: trùng `answer` khi trả lời; khi từ chối là span điểm cao nhất nếu bỏ qua ngưỡng τ (để phân tích từ chối nhầm).
- `latency_ms.generate` là thời gian reader đọc top-k đoạn của câu đó; `retrieve` là thời gian truy hồi của lô chia đều cho số câu.
- `answer(question, qid)` cho demo; `run(questions, out_path, batch_size)` chạy theo lô, ghi dần JSONL, bỏ qua qid đã có (chạy tiếp được), loại dòng cuối ghi dở nếu phiên bị ngắt giữa lúc ghi.
- Module không import code của TV2 (chỉ cần retriever có `search(query, k)` trả hit có `pid`, `score`, `rank`), nên test chạy độc lập.
- Dùng cho E3.8 và làm tùy chọn "Extractive reader" trong demo.

### 5.6 Scripts

| Script | Việc làm |
|---|---|
| `run_rag.py --config ...` | Nạp câu hỏi theo `eval.split` và lọc bằng `eval.subset_file` → dựng retriever (qua factory) và generator (LLM hoặc reader) → `run` → `outputs/rag/<exp_id>/<split>.jsonl`. Cờ `--make-subset 1000` (chạy **một lần**, task T2-TV3-03) tạo `configs/rag/subsets/test1000_qids.txt` bằng cách lấy mẫu phân tầng theo có/không đáp án, seed 42 |
| `run_reader.py --config ...` | Như `run_rag.py` nhưng generator là extractive reader: dựng retriever từ `retriever_config`, nạp `QAPredictor` từ `generator.reader_checkpoint` (τ theo `generator.null_threshold` → `null_threshold_from` → file trong checkpoint) → `ReaderPipeline.run` → `outputs/rag/<exp_id>/<split>.jsonl`. Đánh giá bằng `eval_rag.py` với cùng config |
| `eval_rag.py --config ...` | Output, references và qrels → `rag_metrics.evaluate` → `results/rag/<exp_id>.json` (kèm các phân tách và CI); in 5 ví dụ tốt và 5 ví dụ xấu |
| `sample_for_annotation.py` | Theo [04 §8](../04-thi-nghiem-va-danh-gia.md#8-giao-thức-đánh-giá-ảo-giác): chọn qid, gom output của các điều kiện, xáo thứ tự, ghi batch ẩn điều kiện và file khóa |

## 6. Cấu hình (`configs/rag/*.yaml`)

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `exp_id` | `E3.x` | |
| `mode` | `rag` | `closed_book` / `rag` / `oracle` / `reader` |
| `retriever_config` | `configs/retrieval/hybrid_rrf.yaml` | `null` với closed-book và oracle |
| `top_k` | 5 | Ablation E3.6: 1, 3, 5 |
| `generator.type` | `llm` | `llm` hoặc `reader` |
| `generator.model_id` / `quantization` / `adapter` | _(LLM chính)_ / `4bit` / `null` | `adapter` dùng cho E5.1 |
| `generator.reader_checkpoint` | `outputs/qa/E1.1` hoặc HF id | Khi `type = reader`. E3.8 dùng `truongdinh/viqa-xlmr-large-E1.3` |
| `generator.reader_exp_id` / `qa_config` | `E1.3` / `configs/qa/xlmr_large.yaml` | Khi `type = reader`: tên ghi vào `generator`; lấy `preprocess`/`postprocess` giống lúc đánh giá QA |
| `generator.null_threshold` / `null_threshold_from` | `null` / `results/qa/E1.3.json` | Khi `type = reader`: τ đã tune trên val |
| `generator.max_new_tokens` / `batch_size` | 128 / 8 | |
| `prompt.version` / `few_shot` | `v1` / true | |
| `eval.split` / `subset_file` | `test` / `configs/rag/subsets/test1000_qids.txt` | |
| `eval.references` / `qrels` | `data/processed/viquad/test.jsonl` / `data/processed/qrels/viquad_test.jsonl` | Kho quy chế dùng `data/manual/quyche_qa_test.jsonl` và `quyche_test.jsonl` |
| `corpus` | `data/processed/corpus/viquad_corpus.jsonl` | Dùng cho chế độ oracle và để hiển thị nguồn |
| `output_dir` | `outputs/rag/<exp_id>` | |

## 7. Lệnh chạy dự kiến

```bash
python scripts/rag/run_rag.py  --config configs/rag/rag_hybrid.yaml --make-subset 1000   # chỉ chạy một lần
python scripts/rag/run_rag.py  --config configs/rag/closed_book.yaml
python scripts/rag/run_rag.py  --config configs/rag/rag_hybrid.yaml
python scripts/rag/eval_rag.py --config configs/rag/rag_hybrid.yaml
python scripts/rag/run_rag.py  --config configs/rag/rag_hybrid.yaml --set exp_id=E3.6 --set top_k=3
python scripts/rag/run_reader.py --config configs/rag/reader_hybrid.yaml
python scripts/rag/eval_rag.py   --config configs/rag/reader_hybrid.yaml
python scripts/rag/sample_for_annotation.py --exps E3.1 E3.4 E5.1 --n 60 --shared 50
```

## 8. Kiểm thử

| Test | Nội dung |
|---|---|
| `test_prompts.py` | Đánh số đúng [1..k]; có tiêu đề; few-shot không chứa qid của test; các version khác nhau thì tạo prompt khác nhau |
| `test_generation_postprocess.py` | Tách đúng `[2]`, `[1][3]`; bỏ chỉ số ngoài khoảng; nhận diện các biến thể của câu từ chối; cắt bỏ phần mô hình lặp lại prompt |
| `test_rag_pipeline.py` | Dùng retriever giả và generator giả: output đúng schema 3.7; chế độ oracle dùng đúng `gold_pids`; chạy tiếp được (chạy lần hai không sinh lại qid đã có) |
| `test_reader_pipeline.py` | Retriever giả + predictor giả và `QAPredictor` với model tí hon: đủ trường 3.7, `mode = "reader"`, `cited_pids` đúng hoặc `[]` khi từ chối (τ rất âm), tôn trọng `top_k`, chạy tiếp được kể cả khi dòng cuối ghi dở |

## 9. Lưu ý kỹ thuật

- **Padding trái** khi sinh theo batch với decoder-only, và **padding phải** khi huấn luyện (LoRA). Đặt sai thì kết quả sẽ sai mà không báo lỗi.
- Mỗi model có **chat template riêng**. Luôn dùng `apply_chat_template` của tokenizer, không tự ghép chuỗi.
- T4 không có bf16. Một số model khi chạy fp16 có thể ra NaN/inf; khi đó dùng 4-bit NF4 với compute fp16 hoặc đổi model.
- Tiếng Việt thường tốn nhiều token hơn tiếng Anh, nên kiểm tra `n_input_tokens` khi top-k lớn.
- **Không chọn prompt hay top-k bằng test.** Chọn bằng val, rồi chạy test1000 một lần.
- Ghi `prompt_version`, `model_id`, `adapter` vào mọi output. Khi so sánh thì chỉ thay đổi đúng một yếu tố.
- Khi chấm EM, câu trả lời sinh ra thường dài hơn span gold. Báo cáo cả F1 và Contain, và phân tích riêng hiện tượng này.

## 10. Definition of Done

- [x] Đã chốt LLM chính và dự phòng (T1); closed-book smoke có số liệu (T1).
- [x] Pipeline v1 chạy được mọi chế độ (closed_book, rag, oracle) và chạy tiếp được; test xanh 22/22 (T2).
- [ ] E3.1–E3.6 và E3.8 có kết quả trên test1000 (T2); E6.2 và phần đánh giá LoRA xong (T3).
- [ ] Demo dùng pipeline này; test xanh; lịch sử version prompt được ghi đầy đủ.

## 11. Câu hỏi vấn đáp liên quan

Xem [07 §6](../07-on-tap-van-dap.md#6-tv3-llm-rag-ảo-giác-và-demo): decoding, lượng tử hóa, chat template, prompt, closed-book và oracle, top-k, padding trái, vì sao EM thấp.
