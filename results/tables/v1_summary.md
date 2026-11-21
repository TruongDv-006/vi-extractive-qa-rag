# Bảng kết quả v1 (đóng băng cuối tuần 2)

- **Ngày đóng băng:** 2026-11-21 (task `T2-ALL-05`, [docs/01 §8](../../docs/01-ke-hoach-4-tuan.md)).
- **Cách lập:** điền tay từ các file JSON trong `results/`. Đến T4, file này sẽ được thay bằng bảng sinh tự động từ `scripts/report/make_tables.py` (TV2).
- **Nguồn từng phần:**

| Phần | Nhánh | Commit | File |
|---|---|---|---|
| QA (TV1) | `tv1/qa-xlmr-full` (working tree) | `3a16800` | `results/qa/E1.0.json` … `E1.4.json`, `E1.7.json` |
| Retrieval (TV2) | `origin/tv2/bm25-inverted-index` | `45748b5` | `results/retrieval/E2.1.json`, `E2.1_test.json`, `E2.2.json`, `E2.2_test.json`, `E2.3.json` |
| RAG (TV3) | `origin/tv2/bm25-inverted-index` | `45748b5` | `results/rag/E3.1.json`, `E3.2.json`, `E3.5.json` |
| E3.8 (TV1) | `tv1/qa-xlmr-full` (working tree) | `6723442` + notebook `run_reader.ipynb` | `results/rag/E3.8.json` |
| Model LLM, `prompt_version` của RAG | `origin/tv3/rag-pipeline` | `9c6b92d` | `configs/rag/{closed_book,rag_bm25,rag_oracle}.yaml` (JSON của E3.x chưa ghi hai trường này) |

Các file trong `results/` trên `origin/tv3/rag-pipeline` (`9c6b92d`) giống hệt bản trên nhánh TV2. Nhánh `origin/tv3/llm-smoke-test` (`18dca47`) cũ hơn: chỉ có `E3.1.json` và `llm_smoke_test.md`, không có số nào mới.

Định nghĩa metric: [docs/04 §2](../../docs/04-thi-nghiem-va-danh-gia.md). Schema file kết quả: [docs/03 §3.10](../../docs/03-luong-du-lieu-va-giao-dien.md#310-file-kết-quả-resultsmoduleexp_idjson-mọi-người).

---

## 1. Extractive QA (UIT-ViQuAD 2.0)

### 1.1 So sánh mô hình trên **test** (3.814 câu: 2.653 HasAns, 1.161 NoAns)

τ (ngưỡng null) được tune trên **val** rồi áp nguyên lên test (`null_threshold_tuned_on = "val"`).

| exp_id | Mô hình | EM | F1 | HasAns F1 | NoAns | τ | Epoch (tốt nhất / tổng) | Train (phút) | F1 val (cùng τ) |
|---|---|---|---|---|---|---|---|---|---|
| — | Baseline luôn trả rỗng | 30,44 | 30,44 | 0,00 | 100,00 | — | — | — | 32,91 |
| E1.1 | XLM-R-base | 53,46 | 62,59 | 65,22 | 56,59 | 0,27 | 3 / 3 | 33,2 (T4 x2) | 64,37 |
| E1.2 | PhoBERT-base-v2 (RDRSegmenter) | 60,88 | 70,88 | 73,59 | 64,69 | −0,31 | 3 / 3 | 21,5 (T4 x2) | 70,58 |
| E1.3 | XLM-R-large | **62,51** | **72,07** | 72,32 | **71,49** | −1,28 | 2 / 2 | 89,5 (T4 x1) | 74,59 |
| E1.4 | PhoBERT-large (RDRSegmenter) | 59,02 | 69,36 | 69,85 | 68,22 | −1,47 | 2 / 2 | 64,2 (T4 x1) | 70,42 |

- Cột: EM = `metrics.exact`, F1 = `metrics.f1`, HasAns F1 = `metrics.HasAns_f1`, NoAns = `metrics.NoAns_exact`, τ = `null_threshold`, epoch = `best_epoch` / `config.train.num_epochs`, train = `runtime_minutes` (`hardware`), F1 val = `val_metrics.f1`.
- Baseline luôn trả rỗng: EM = F1 = tỉ lệ câu NoAns = `NoAns_total / total` (test 1.161/3.814; val 1.159/3.522, lấy từ cùng các file E1.x). Không phải một lần chạy riêng.
- **E1.0** (smoke, 20% train, 1 epoch, val) chỉ dùng để kiểm tra pipeline, **không** đưa vào so sánh: val EM 33,42, F1 35,61, gần bằng baseline rỗng trên val (32,91).

### 1.2 Sweep learning rate E1.7 (XLM-R-base, 1 epoch, **val** 3.522 câu)

| Lần chạy | lr | EM | F1 | HasAns F1 | NoAns | τ | Epoch tốt nhất | Thời gian (phút) |
|---|---|---|---|---|---|---|---|---|
| E1.7-lr2e-5 | 2e-5 | 40,86 | 53,35 | 61,40 | 36,93 | 0,22 | 1 | 11,6 |
| E1.7-lr3e-5 | 3e-5 | **42,22** | **55,10** | 62,96 | **39,09** | 0,20 | 1 | 11,9 |
| E1.7-lr5e-5 | 5e-5 | 40,77 | 54,87 | **68,80** | 26,49 | 0,74 | 1 | 11,2 |

Nguồn: `runs[]` trong `results/qa/E1.7.json` (`best` = lr 3e-5). Chạy trên T4 x1.

---

## 2. Retrieval (kho đoạn ViQuAD 2.0)

### 2.1 Val (3.522 câu)

| exp_id | Cấu hình | R@1 | R@5 | R@10 | R@20 | R@100 | MRR@10 | nDCG@10 | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| E2.1 | BM25 tự cài, âm tiết | 71,92 | 87,22 | 91,68 | **94,78** | 98,38 | 78,71 | 81,86 | 41,42 | 76,97 |
| E2.2 | BM25 tự cài, từ (đã tách từ) | **73,62** | **88,56** | **92,53** | 94,66 | **98,69** | **80,20** | **83,20** | 18,18 | 30,47 |
| E2.3 | bm25s (đối chiếu với E2.1) | 71,92 | 87,22 | 91,68 | 94,78 | 98,38 | 78,71 | 81,86 | 0,00 | 0,00 |

E2.3 là kiểm tra tính đúng, không phải một hệ thống để so sánh: top-10 trùng khớp 100% (`top10_exact_match_rate` = `top10_overlap_rate` = 100,00), chênh lệch điểm lớn nhất `max_abs_score_diff` = 1,242e-05. Độ trễ 0,00 là giá trị ghi trong JSON, nhiều khả năng do không đo chứ không phải độ trễ thật.

### 2.2 Test (3.814 câu)

| exp_id | Cấu hình | R@1 | R@5 | R@10 | R@20 | R@100 | MRR@10 | nDCG@10 | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| E2.1 | BM25 tự cài, âm tiết | 64,45 | 84,08 | 88,57 | **92,29** | **97,12** | 72,70 | 76,56 | 13,99 | 28,62 |
| E2.2 | BM25 tự cài, từ (đã tách từ) | **66,39** | **84,24** | **88,73** | **92,29** | 96,98 | **74,05** | **77,62** | 11,63 | 22,16 |

### 2.3 Answer recall (đoạn top-k có chứa chuỗi đáp án)

| exp_id | Tập | AR@1 | AR@5 | AR@10 | AR@20 | AR@100 |
|---|---|---|---|---|---|---|
| E2.1 | val | 74,95 | 89,50 | 93,82 | 96,40 | 99,15 |
| E2.2 | val | 76,47 | 90,61 | 94,16 | 96,02 | 99,11 |
| E2.1 | test | 68,90 | 87,67 | 91,59 | 94,65 | 98,23 |
| E2.2 | test | 70,98 | 88,01 | 91,78 | 94,61 | 98,30 |

Khóa JSON: R@k = `recall@k`, AR@k = `answer_recall@k`, `mrr@10`, `ndcg@10`, p50/p95 = `latency_p50_ms` / `latency_p95_ms`. Tất cả chạy trên CPU. File val: `E2.x.json`; file test: `E2.x_test.json`.

---

## 3. RAG end-to-end

LLM: `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4, `max_new_tokens` 128 (theo config). Model và `prompt_version` lấy từ config vì JSON chưa ghi.

### 3.1 Chất lượng câu trả lời

| exp_id | Cấu hình | Tập đánh giá | prompt | top-k | EM | F1 | Contain | HasAns EM | HasAns F1 | HasAns Contain | NoAns EM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E3.1 | Closed-book | **val_smoke_200** (134 HasAns / 66 NoAns) | v0 | 0 | 0,50 | 5,23 | 4,48 | 0,75 | 7,81 | — | 0,00 |
| E3.2 | RAG + BM25 âm tiết (E2.1) | test1000 (696 / 304) | v1 | 5 | 35,00 | 52,92 | 44,30 | 31,03 | 56,78 | 44,40 | 44,08 |
| E3.5 | RAG + Oracle (đoạn đúng) | test1000 (696 / 304) | v1 | 1 | 29,90 | 30,35 | 30,00 | 0,86 | 1,51 | 1,01 | **96,38** |
| E3.8 | Hybrid RRF + reader XLM-R-large (E1.3) | test1000 (696 / 304) | none | 5 | **54,50** | **63,72** | **60,40** | **52,44** | **65,68** | **60,92** | 59,21 |

### 3.2 Từ chối, trích nguồn, độ trễ

| exp_id | Refusal P | Refusal R | Refusal F1 | Từ chối nhầm | Tỉ lệ từ chối | Citation acc. | Truy hồi (ms) | Sinh (ms) | Tổng (ms) |
|---|---|---|---|---|---|---|---|---|---|
| E3.1 | — | — | — | — | 0,00 | — | — | — | — |
| E3.2 | 59,56 | 44,08 | 50,66 | **13,07** | — | 0,00 | 15,97 | 4.434,44 | 4.450,42 |
| E3.5 | 31,04 | **96,38** | 46,96 | 93,53 | — | 0,00 | 0,00 | 597,21 | 597,21 |
| E3.8 | **60,61** | 59,21 | **59,90** | 16,81 | — | **71,84** | 35,25 | **98,13** | **133,38** |

Khóa JSON: `exact`, `f1`, `contain`, `has_ans_exact`, `has_ans_f1`, `has_ans_contain`, `no_ans_exact`, `refusal_precision`, `refusal_recall`, `refusal_f1`, `false_refusal_rate` (từ chối nhầm trên câu HasAns), `refusal_rate` (chỉ có ở E3.1), `citation_acc`, `latency_retrieve_ms`, `latency_generate_ms`, `latency_total_ms`. Độ trễ tính trung bình mỗi câu, `batch_size` 8 (theo config). Phần cứng E3.1: Kaggle T4 x1; E3.2 và E3.5 không ghi phần cứng.

---

## 4. Còn thiếu cho v1

Đây là các thí nghiệm mà ma trận [docs/04 §4](../../docs/04-thi-nghiem-va-danh-gia.md) dự kiến xong trong T2 nhưng đến 2026-11-21 chưa có file kết quả trên các nhánh đã kiểm tra:

| exp_id | Nội dung | Ưu tiên | Người phụ trách |
|---|---|---|---|
| E2.4 | Dense multilingual-e5-base (val, test) | BB | TV2 |
| E2.5 | Dense bge-m3 (val, test) | MR | TV2 |
| E2.6 | Dense vietnamese-bi-encoder (val, test) | MR | TV2 |
| E2.7 | Hybrid RRF (val, test) | MR | TV2 |
| E2.8 | Hybrid weighted α (val, test) | MR | TV2 |
| E3.1 | Closed-book trên **test1000** với prompt v1 (hiện chỉ có val_smoke_200, prompt v0) | MR | TV3 |
| E3.3 | RAG + Dense | BB | TV3 |
| E3.4 | RAG + Hybrid | MR | TV3 |
| E3.6 | Ablation top-k {1, 3, 5} | MR | TV3 |

Các mục có lịch T2–T3 (E3.7, E4.3) chưa bắt buộc cho v1. Tất cả file JSON hiện có đều chưa có trường `ci95` (bootstrap CI, docs/04 nguyên tắc 6). Ngoài ra, sổ đăng ký trong `results/README.md` trên nhánh TV2 vẫn ghi trạng thái `chưa` cho E2.1–E2.3, E3.1, E3.2 và E3.5, dù các thí nghiệm này đã có file.

---

## 5. Lưu ý khi đọc

- **Dấu thập phân:** file này dùng **dấu phẩy** và dấu chấm phân cách hàng nghìn, theo quy ước tiếng Việt của báo cáo và `results/README.md`. JSON gốc dùng dấu chấm. Số làm tròn 2 chữ số như trong JSON; τ làm tròn từ giá trị đầy đủ (vd. 0,265625 → 0,27).
- **Split:** val được tách từ train theo title; test là dev chính thức. Số QA ở §1.1 là **test**, với τ chỉ tune trên val. E1.7 và E2.3 chỉ có val. Không so sánh trực tiếp một số val với một số test.
- **RAG không cùng tập:** E3.2 và E3.5 dùng test1000 (`configs/rag/subsets/test1000_qids.txt`). E3.1 dùng 200 câu val với prompt v0, nên **không** so sánh trực tiếp với E3.2/E3.5.
- **Kết quả RAG cần kiểm tra lại trước milestone:** E3.5 (Oracle, được thiết kế làm cận trên) lại có F1 thấp hơn E3.2, do từ chối nhầm 93,53% câu HasAns. `citation_acc` bằng 0,00 ở cả E3.2 và E3.5, trong khi smoke test ghi nhận Qwen2.5-7B trích nguồn đúng 10/10. Các con số này có thể do lỗi pipeline hoặc lỗi tính metric, chưa nên dùng làm kết luận.
- **Độ trễ retrieval** của các lần đo val và test không so sánh được với nhau (cùng là E2.1 nhưng p50 val 41,42 ms, p50 test 13,99 ms). Độ trễ 0,00 ở E2.3 và ở bước truy hồi của E3.5 nghĩa là không đo.
- **Chưa có khoảng tin cậy:** chưa có bootstrap CI cho bất kỳ số nào, vì vậy các chênh lệch nhỏ (vd. E2.1 so với E2.2 trên test, R@10 88,57 so với 88,73) chưa đủ cơ sở để kết luận.
