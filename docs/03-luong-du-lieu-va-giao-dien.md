# 03. Luồng dữ liệu, schema và giao diện giữa các module

> **Trạng thái: v0 (đã chốt ngày 14/11/2026 ở task T1-ALL-04).** Sau khi chốt, mọi thay đổi phải đi qua PR có nhãn `interface-change` và được ghi vào [mục 6](#6-lịch-sử-thay-đổi-giao-diện).
> Nhờ có file này mà 3 người làm song song được: ai cũng biết mình nhận vào gì và trả ra gì.

## 1. Luồng dữ liệu tổng thể

```mermaid
flowchart TD
  RAW["data/raw/viquad2 (JSON gốc)"] -->|prepare_viquad| QA["data/processed/viquad/(train, val, test).jsonl"]
  QA -->|build_corpus| CORP["data/processed/corpus/viquad_corpus.jsonl<br/>data/processed/qrels/viquad_(val, test).jsonl"]
  QCRAW["data/raw/quyche (PDF/DOCX)"] -->|prepare_quyche| QCORP["data/processed/corpus/quyche_corpus.jsonl"]
  MAN["data/manual/quyche_qa_test.jsonl"] -->|prepare_quyche| QQREL["data/processed/qrels/quyche_test.jsonl"]
  QA -->|train_qa| QAOUT["outputs/qa/E1.x/<br/>checkpoint, predictions, null_odds"]
  CORP -->|build_index| IDX["outputs/retrieval/index_name/"]
  QCORP -->|build_index| IDX
  IDX -->|eval_retrieval| RUN["outputs/retrieval/runs/E2.x_split.jsonl"]
  QA -->|build_sft_data| SFT["data/processed/sft/(train, val).jsonl"]
  SFT -->|train_lora| LORA["outputs/lora/E5.x/ (adapter)"]
  IDX --> PIPE["run_rag: RAGPipeline / ReaderPipeline"]
  QAOUT --> PIPE
  LORA --> PIPE
  PIPE --> RAGOUT["outputs/rag/E3.x/split.jsonl"]
  QAOUT -->|eval_qa| RES["results/module/E*.json"]
  RUN --> RES
  RAGOUT -->|eval_rag| RES
  RAGOUT -->|sample_for_annotation| ANN["results/hallucination/annotations/*.csv"]
  ANN -->|eval_hallucination| RES
  RES -->|make_tables, make_figures| REP["results/tables, results/figures → reports/"]
```

## 2. Quy ước chung

- Mọi file văn bản dùng **UTF-8**. JSONL có mỗi dòng là một object, ghi với `ensure_ascii=False`.
- **Văn bản được lưu ở dạng NFC** (`normalize_unicode`). Các phép chuẩn hóa mạnh hơn (dấu thanh, lowercase, bỏ dấu câu, qua `normalize_for_match`) **chỉ dùng khi so khớp, đánh index hoặc tính metric**, không ghi đè dữ liệu lưu trữ. Như vậy `answer_start` luôn đúng trên văn bản đã lưu.
- Offset (`answer_start`) tính theo **ký tự** trên chuỗi `context` đã chuẩn hóa NFC.
- Khóa đặt tên `snake_case` bằng tiếng Anh. Giá trị rỗng: chuỗi rỗng `""` hoặc danh sách rỗng `[]`, không dùng `null`, trừ những chỗ ghi rõ.
- Đọc và ghi qua `viqa.common.io`. Hàm `validate_records` báo lỗi nếu thiếu trường bắt buộc.

## 3. Schema từng loại file

### 3.1 Câu hỏi QA: `data/processed/viquad/{train,val,test}.jsonl` (TV1)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `qid` | str | ✓ | `{split_origin}_{uit_id}`, vd. `train_uit_000001`, `dev_uit_000001` (xem mục 4) |
| `title` | str | ✓ | Tiêu đề bài Wikipedia, dùng để chia split theo bài viết |
| `doc_id` | str | ✓ | ID bài viết (xem mục 4) |
| `pid` | str | ✓ | ID đoạn văn trong kho, cũng chính là đoạn đúng (gold) của câu hỏi |
| `context` | str | ✓ | Đoạn văn (NFC) |
| `question` | str | ✓ | Câu hỏi (NFC) |
| `answers` | object | ✓ | `{"text": [str, ...], "answer_start": [int, ...]}`. Cả hai danh sách rỗng nếu không có đáp án |
| `is_impossible` | bool | ✓ | `true` nghĩa là câu hỏi không có đáp án trong đoạn |
| `plausible_answers` | object | – | Đáp án "gây nhiễu" của câu không có đáp án (nếu dữ liệu gốc có), cùng định dạng với `answers` |
| `split_origin` | str | ✓ | Split gốc trước khi tách: `"train"` hoặc `"dev"` |

### 3.2 Kho đoạn văn: `data/processed/corpus/{viquad,quyche}_corpus.jsonl` (TV2)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `pid` | str | ✓ | ID đoạn, duy nhất trong kho |
| `doc_id` | str | ✓ | ID tài liệu cha (bài Wikipedia hoặc văn bản quy chế) |
| `title` | str | ✓ | ViQuAD: tiêu đề bài viết. Quy chế: `"Điều 12. <tên điều>"` |
| `text` | str | ✓ | Nội dung đoạn (NFC). Với quy chế, phần đầu là tiêu đề Điều |
| `source` | str | ✓ | `"viquad"` hoặc `"quyche"` |
| `meta` | object | – | ViQuAD: `{"split_origin": "train"}`. Quy chế: `{"file", "chuong", "dieu", "ten_dieu", "khoan", "page"}` |

### 3.3 Qrels (câu hỏi → đoạn đúng): `data/processed/qrels/{viquad_val,viquad_test,quyche_test}.jsonl` (TV2)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `qid` | str | ✓ | |
| `question` | str | ✓ | Lặp lại cho tiện khi debug |
| `pids` | list[str] | ✓ | Các đoạn đúng. ViQuAD có đúng 1 đoạn: đoạn mà câu hỏi được viết dựa trên, **kể cả câu không có đáp án** |
| `answerable` | bool | ✓ | |
| `answers` | list[str] | – | Dùng để tính answer-recall@k |

### 3.4 Câu hỏi quy chế tự soạn: `data/manual/quyche_qa_test.jsonl` (cả nhóm, có commit)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `qid` | str | ✓ | `qc_q001`, `qc_q002`... |
| `question` | str | ✓ | |
| `answer` | str | ✓ | Câu trả lời tham chiếu ngắn; `""` nếu không có trong quy chế |
| `answerable` | bool | ✓ | |
| `article_refs` | list[str] | ✓ | Vd. `["Điều 12, Khoản 3"]`; `[]` nếu không có |
| `gold_pids` | list[str] | – | Điền tự động khi chạy `prepare_quyche` (ánh xạ từ `article_refs`) |
| `type` | str | ✓ | `su_kien` / `dieu_kien` / `so_lieu` / `quy_trinh` / `khong_co` |
| `author` | str | ✓ | `tv1` / `tv2` / `tv3` |

### 3.5 Kết quả truy hồi (run): `outputs/retrieval/runs/{exp_id}_{split}.jsonl` (TV2)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `qid` | str | ✓ | |
| `hits` | list[object] | ✓ | `[{"pid": str, "score": float, "rank": int}]`, sắp giảm dần theo `score`, `rank` bắt đầu từ 1. Hai đoạn bằng điểm thì xếp theo `pid` để kết quả ổn định |
| `retriever` | str | ✓ | Vd. `"bm25_syllable"`, `"dense_me5_base"`, `"hybrid_rrf"` |
| `latency_ms` | float | ✓ | Thời gian xử lý câu hỏi này (không tính thời gian nạp model) |

### 3.6 Dự đoán QA: `outputs/qa/{exp_id}/` (TV1)

| File | Định dạng | Mô tả |
|---|---|---|
| `predictions_{split}.json` | `{qid: "answer text"}` | `""` nghĩa là không có đáp án. Tương thích định dạng SQuAD v2 |
| `null_odds_{split}.json` | `{qid: float}` | `null_score − best_non_null_score`, dùng để tune ngưỡng τ |
| `nbest_{split}.jsonl` | `{"qid", "candidates": [{"text", "score", "start_char", "end_char"}]}` | Tùy chọn, dùng khi phân tích lỗi |
| `config.yaml` | YAML | Config đã resolve của lần chạy |

### 3.7 Output RAG: `outputs/rag/{exp_id}/{split}.jsonl` (TV3)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `qid` | str | ✓ | |
| `question` | str | ✓ | |
| `answer` | str | ✓ | Câu trả lời cuối sau hậu xử lý (đã bỏ ký hiệu `[i]`) |
| `abstained` | bool | ✓ | `true` nếu là câu từ chối |
| `cited_pids` | list[str] | ✓ | Nguồn mô hình trích dẫn (từ `[i]` ánh xạ sang `pid`) |
| `retrieved` | list[object] | ✓ | `[{"pid", "score", "rank"}]` là các đoạn đưa vào prompt; `[]` nếu closed-book |
| `mode` | str | ✓ | `closed_book` / `rag` / `oracle` / `reader` |
| `retriever` | str | ✓ | Tên retriever, hoặc `"none"`, `"oracle"` |
| `generator` | str | ✓ | Model id (vd. `"Qwen/Qwen2.5-3B-Instruct"`) hoặc `"reader:E1.1"` |
| `adapter` | str | – | Đường dẫn hoặc HF id của LoRA adapter, nếu có |
| `prompt_version` | str | ✓ | Vd. `"v1"` |
| `top_k` | int | ✓ | |
| `raw_output` | str | ✓ | Output thô của LLM, hoặc span thô của reader |
| `latency_ms` | object | ✓ | `{"retrieve": float, "generate": float}` |
| `n_input_tokens`, `n_output_tokens` | int | – | Dùng để phân tích chi phí |

### 3.8 Dữ liệu SFT cho LoRA: `data/processed/sft/{train,val}.jsonl` (TV1)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `id` | str | ✓ | `sft_<qid>` |
| `messages` | list[object] | ✓ | `[{"role": "system" \| "user" \| "assistant", "content": str}]`. Phần user dùng **cùng template** với `prompts.py` |
| `is_impossible` | bool | ✓ | |
| `source_qid` | str | ✓ | Bắt buộc thuộc split train |
| `gold_position` | int | – | Vị trí `[i]` của đoạn đúng trong prompt (để kiểm tra) |
| `prompt_version` | str | ✓ | |

### 3.9 Gán nhãn ảo giác: `results/hallucination/annotations/` (TV3 tạo, cả nhóm điền)

`batch{n}_{tvX}.csv` là file người gán nhìn thấy. Thứ tự đã xáo trộn và **không có cột điều kiện**, để người gán không biết câu trả lời đến từ cấu hình nào.

| Cột | Mô tả |
|---|---|
| `sample_id` | `s0001`... |
| `question`, `gold_answer` | Câu hỏi và đáp án tham chiếu (`""` nếu không có đáp án) |
| `context` | Các đoạn đã đưa vào prompt (rút gọn, có đánh số) |
| `answer` | Câu trả lời cần chấm |
| `label` | Một trong 6 nhãn: `dung_co_can_cu`, `dung_khong_can_cu`, `sai_bia`, `sai_mau_thuan`, `tu_choi_dung`, `tu_choi_sai` |
| `note` | Ghi chú, không bắt buộc |

`key_batch{n}.csv` gồm `sample_id, qid, exp_id, condition`. Chỉ dùng khi tính kết quả, người gán không mở file này.

### 3.10 File kết quả: `results/{module}/{exp_id}.json` (mọi người)

```json
{
  "exp_id": "E1.1",
  "module": "qa",
  "description": "XLM-R-base, huấn luyện đầy đủ",
  "owner": "tv1",
  "date": "2026-11-17",
  "config_path": "configs/qa/xlmr_base.yaml",
  "config": {"...": "config đã resolve"},
  "git_commit": "abc1234",
  "wandb_url": "https://wandb.ai/...",
  "split": "test",
  "n_examples": 0,
  "hardware": "Kaggle T4 x1",
  "runtime_minutes": 0,
  "metrics": {"exact": 0.0, "f1": 0.0, "HasAns_f1": 0.0, "NoAns_exact": 0.0},
  "ci95": {"f1": [0.0, 0.0]},
  "artifacts": {"checkpoint": "hf://<org>/<repo>", "predictions": "outputs/qa/E1.1/predictions_test.json"}
}
```

Các metric cụ thể của từng module được định nghĩa ở [04](04-thi-nghiem-va-danh-gia.md). Tỉ lệ (%) được lưu ở dạng **số thực trong khoảng 0–100** với 2 chữ số thập phân.

## 4. Quy ước ID

| ID | Định dạng | Ví dụ | Ghi chú |
|---|---|---|---|
| `qid` (ViQuAD) | `{split_origin}_{uit_id}` | `train_uit_000001`, `dev_uit_000001` | Bản mirror đánh số lại `uit_id` từ đầu trong mỗi file nên train và dev bị trùng ID; thêm tiền tố split gốc để `qid` duy nhất. Không đổi giữa các phiên bản dữ liệu |
| `doc_id` (ViQuAD) | `vqd_{doc_idx:04d}` | `vqd_0012` | `doc_idx` đánh theo thứ tự xuất hiện của bài viết trong file train gốc rồi đến file dev gốc |
| `pid` (ViQuAD) | `vq_{doc_idx:04d}_{para_idx:03d}` | `vq_0012_003` | `para_idx` là thứ tự đoạn trong bài. Đoạn có nội dung trùng hệt (sau NFC) dùng chung một `pid` |
| `qid` (quy chế) | `qc_q{n:03d}` | `qc_q017` | |
| `doc_id` (quy chế) | `qcd_{mã}` | `qcd_qd2023` | `mã` là mã ngắn của văn bản, ghi trong data/README.md |
| `pid` (quy chế) | `qc_{mã}_d{dieu:03d}_c{chunk:02d}` | `qc_qd2023_d012_c01` | `chunk` là chỉ số chunk trong Điều (theo Khoản) |
| `exp_id` | `E{nhóm}.{số}` | `E3.4` | Xem ma trận ở [04](04-thi-nghiem-va-danh-gia.md) |
| `sample_id` | `s{n:04d}` | `s0042` | Dùng trong file gán nhãn |

Quy trình sinh ID phải **xác định (deterministic)**: chạy lại script trên cùng dữ liệu thì ra cùng ID. Có test kiểm tra điều này.

## 5. Giao diện giữa các module

Bảng dưới mô tả **hợp đồng** của từng module: tên, đầu vào, đầu ra. Đây là đặc tả, chưa phải code. Chi tiết nằm trong doc module.

### 5.1 `viqa.common` (TV2)

| Thành phần | Vào | Ra | Ghi chú |
|---|---|---|---|
| `load_config(path, overrides)` | Đường dẫn YAML, danh sách `"a.b=c"` | dict đã resolve | Kế thừa qua `base:`, merge sâu, tự ép kiểu số và bool |
| `add_common_args(parser)` | argparse parser | — | Thêm `--config`, `--set` (lặp được), `--dry-run` |
| `read_jsonl` / `write_jsonl` / `append_jsonl` | Đường dẫn (và danh sách bản ghi) | list[dict] / — | UTF-8, tự tạo thư mục cha |
| `validate_records(records, schema_name)` | Bản ghi, tên schema ở mục 3 | — (báo lỗi nếu sai) | |
| `set_seed(seed)` | int | — | random, numpy, torch, cuda |
| `init_tracking(cfg, job_type)` | Config, `"train"` / `"eval"` / `"index"` / `"generate"` | W&B run | Ghi git hash; tự tắt khi chạy test |
| `Timer` | — | thời gian (ms) | Dùng dạng context manager |

### 5.2 `viqa.text` (TV2)

| Thành phần | Vào | Ra | Ghi chú |
|---|---|---|---|
| `normalize_unicode(text)` | str | str | NFC, gộp khoảng trắng, bỏ ký tự ẩn. **Dùng khi lưu dữ liệu** |
| `normalize_tone(text)` | str | str | Thống nhất vị trí dấu thanh (vd. "hoà" → "hòa") |
| `normalize_for_match(text)` | str | str | NFC + dấu thanh + lowercase + bỏ dấu câu. **Dùng khi so khớp, index, metric** |
| `segment(text, backend)` | str, `"vncorenlp"` / `"pyvi"` / `"underthesea"` | str | Các âm tiết trong một từ nối bằng `_`. Có cache |
| `tokenize_for_bm25(text, mode, stopwords)` | str, `"syllable"` / `"word"`, bool | list[str] | |

### 5.3 `viqa.data` (TV1, TV2)

| Thành phần | Vào | Ra |
|---|---|---|
| `viquad.load_raw(path_or_hf_id)` | Nguồn dữ liệu | list bản ghi theo schema 3.1 (chưa chia split) |
| `viquad.split_by_title(records, val_ratio, seed)` | Bản ghi train gốc | (train, val) |
| `corpus.build_viquad_corpus(split_files)` | Đường dẫn các split | (passages theo 3.2, qrels theo 3.3) |
| `quyche.extract_text(file)` / `quyche.parse_structure(text)` | PDF/DOCX / text | text theo trang / danh sách Điều kèm Khoản |
| `chunking.chunk_by_structure(articles, max_words)` | Danh sách Điều | passages theo 3.2 |

### 5.4 `viqa.retrieval` (TV2)

| Thành phần | Vào | Ra | Ghi chú |
|---|---|---|---|
| `Hit` | — | `(pid, score, rank)` | |
| `Retriever.build(passages)` | list passage | — | Dựng index |
| `Retriever.save(dir)` / `Retriever.load(dir)` | Thư mục | — / Retriever | |
| `Retriever.search(query, k)` | str, int | list[Hit] | |
| `Retriever.batch_search(queries, k)` | list[str], int | list[list[Hit]] | |
| `HybridRetriever(retrievers, method, params)` | Danh sách retriever, `"rrf"` / `"weighted"` | Retriever | |
| `build_retriever(cfg)` | Config retrieval | Retriever đã nạp index | **Điểm vào duy nhất** mà `rag/` và `app/` dùng |

### 5.5 `viqa.qa` (TV1)

| Thành phần | Vào | Ra | Ghi chú |
|---|---|---|---|
| `QAPredictor.from_pretrained(path_or_hub_id, cfg)` | Checkpoint | QAPredictor | Tự nhận biết XLM-R hay PhoBERT |
| `QAPredictor.predict(question, context)` | str, str | Answer: `{text, score, start_char, end_char, is_null, null_score, null_odds, candidates}` | `null_odds`, `candidates` (n-best) thêm ở T2 để phân tích lỗi; chỉ thêm trường, không đổi trường cũ |
| `QAPredictor.predict_batch(pairs)` | list[(q, c)] | list[Answer] | |
| `QAPredictor.predict_over_passages(question, passages)` | str, list passage | Answer kèm `pid` | Lấy span có điểm cao nhất trên mọi đoạn; nếu tất cả đều null thì trả rỗng |

### 5.6 `viqa.generation` (TV3)

| Thành phần | Vào | Ra | Ghi chú |
|---|---|---|---|
| `LLMGenerator(model_id, quantization, adapter, gen_cfg)` | | Generator | fp16 hoặc 4-bit, greedy |
| `LLMGenerator.generate(batch_messages)` | list[messages] | list[`{text, n_in, n_out, ms}`] | Padding trái |
| `build_prompt(question, passages, version, mode)` | | messages | `prompts.py`, đánh số [1..k] |
| `parse_output(raw, passages)` | str, list passage | `{answer, abstained, cited_pids}` | `postprocess.py` |

### 5.7 `viqa.rag` (TV3, TV1)

| Thành phần | Vào | Ra | Ghi chú |
|---|---|---|---|
| `RAGPipeline(retriever, generator, prompt_version, top_k, mode)` | | Pipeline | `mode`: `closed_book` / `rag` / `oracle` |
| `RAGPipeline.answer(question, qid, gold_pids)` | | Bản ghi theo 3.7 | Chỉ chế độ `oracle` dùng `gold_pids` |
| `RAGPipeline.run(questions, out_path)` | Danh sách câu hỏi | File JSONL theo 3.7 | Ghi dần, bỏ qua qid đã có (chạy tiếp được) |
| `ReaderPipeline(retriever, qa_predictor, top_k)` | | Pipeline | `mode = "reader"` |

### 5.8 `viqa.evaluation` (TV1, TV2, TV3)

| Thành phần | Vào | Ra |
|---|---|---|
| `qa_metrics.evaluate(predictions, references, null_odds)` | 3.6, 3.1 | `{exact, f1, total, HasAns_exact, HasAns_f1, NoAns_exact, best_f1, best_f1_thresh}` |
| `retrieval_metrics.evaluate(run, qrels, ks)` | 3.5, 3.3 | `{recall@k, mrr@10, ndcg@10, answer_recall@k, latency_p50, latency_p95}` |
| `rag_metrics.evaluate(outputs, references, qrels)` | 3.7, 3.1, 3.3 | `{exact, f1, contain, refusal_precision, refusal_recall, refusal_f1, false_refusal_rate, citation_acc, latency}` kèm phân tách theo có/không có đáp án và theo việc có truy hồi được đoạn đúng hay không |
| `hallucination.merge(annotation_files, key_files)` | 3.9 | Bảng nhãn đầy đủ |
| `hallucination.agreement(labels)` | Nhãn của 3 người trên 50 mẫu chung | `{fleiss_kappa, cohen_pairwise}` |
| `hallucination.auto_judge(samples, method)` | Mẫu, `"nli"` / `"llm"` | Nhãn tự động và điểm |
| `stats.bootstrap_ci(scores, n, seed)` / `stats.paired_bootstrap(a, b, n, seed)` | Điểm theo từng ví dụ | (thấp, cao) / p-value |

## 6. Lịch sử thay đổi giao diện

| Ngày | Phiên bản | Thay đổi | PR | Người |
|---|---|---|---|---|
| 05/11/2026 | v0 | Bản nháp đầu tiên | — | _(điền)_ |
| 15/11/2026 | v0.1 | `qid` ViQuAD đổi từ "giữ nguyên ID gốc" sang `{split_origin}_{uit_id}` vì ID gốc trùng giữa train và dev | — | TV1 |

### Metadata quy chế bổ sung (TV2, 26/11/2026)

Metadata chunk hiện dùng `document_id`, `chapter`, `article_number`, `page_start` và `clause_number` khi tách Khoản. Điều giữ chung chunk có thêm `clause_numbers: list[str]` để ánh xạ chính xác tham chiếu Khoản. Đây là trường metadata tùy chọn, không đổi PID hay các trường bắt buộc của corpus/qrels.
