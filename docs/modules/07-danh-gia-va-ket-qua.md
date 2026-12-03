# Module 07: Đánh giá, phân tích và kết quả

## 1. Mục tiêu

- Cài **tất cả metric** mà đề yêu cầu (EM, F1, Recall@k) và các metric mở rộng (MRR, nDCG, metric RAG, ảo giác, κ), dùng **một chuẩn hóa chung**.
- Phục vụ hai tiêu chí chấm **"Phân tích và báo cáo"** (ablation, phân tích lỗi, giải thích kết quả) và **"tái tạo được bảng kết quả chính"** (yêu cầu về mã nguồn).
- Quản lý `results/` (sổ đăng ký và file kết quả), cùng các script sinh bảng và hình cho báo cáo.

## 2. Phụ trách

| File | Chủ | Reviewer | Tuần |
|---|---|---|---|
| `evaluation/qa_metrics.py` | TV1 | TV2 | T1 |
| `evaluation/retrieval_metrics.py` | TV2 | TV3 | T1 |
| `evaluation/rag_metrics.py` | TV3 | TV1 | T2 |
| `evaluation/hallucination.py`, `scripts/eval/eval_hallucination.py` | TV3 | TV1 | T3 |
| `evaluation/error_analysis.py`, `scripts/eval/error_analysis.py` | TV1 (QA, RAG) và TV2 (retrieval) | luân phiên | T3 |
| `evaluation/stats.py` | TV2 | TV3 | T2–T3 |
| `scripts/report/make_tables.py`, `make_figures.py` | TV2 | TV1 | T4 |
| `results/README.md` (sổ đăng ký) | Mỗi người tự ghi dòng của mình; TV1 rà ở T4 | — | Cả kỳ |

## 3. Cây file

```
src/viqa/evaluation/
├── __init__.py
├── qa_metrics.py            EM, F1, HasAns/NoAns, ngưỡng null tốt nhất
├── retrieval_metrics.py     Recall@k, MRR@10, nDCG@10, answer-recall, độ trễ
├── rag_metrics.py           EM/F1/Contain, metric từ chối, trích dẫn, các phân tách
├── hallucination.py         gộp nhãn, Fleiss/Cohen κ, chấm tự động (NLI/LLM)
├── error_analysis.py        loại câu hỏi, chia nhóm theo độ dài, xuất mẫu lỗi
└── stats.py                 bootstrap CI, paired bootstrap
scripts/eval/
├── eval_hallucination.py
└── error_analysis.py
scripts/report/
├── make_tables.py           results/*.json → results/tables/*.tex|csv
└── make_figures.py          results/*.json, outputs → results/figures/*.pdf|png
results/                     xem results/README.md
notebooks/analysis/          10_tv1_…, 20_tv2_…, 30_tv3_…
```

## 4. Đặc tả từng file

### 4.1 `qa_metrics.py` (TV1)

| Hàm | Mô tả |
|---|---|
| `normalize_answer(s)` | Gọi `viqa.text.normalize_for_match`. **Mọi** module dùng chung hàm này |
| `exact_match(pred, golds)` / `f1_score(pred, golds)` | Định nghĩa ở [04 §2.1](../04-thi-nghiem-va-danh-gia.md#21-extractive-qa-evaluationqa_metricspy). Token là âm tiết; lấy max qua các đáp án; câu không có đáp án thì gold là `[""]` |
| `evaluate(predictions, references, null_odds=None)` | Trả `exact`, `f1`, `total`, `HasAns_exact`, `HasAns_f1`, `HasAns_total`, `NoAns_exact`, `NoAns_total`. Nếu có `null_odds` thì thêm `best_exact`, `best_f1`, `best_f1_thresh` |
| `find_best_threshold(null_odds, scores, has_ans)` | Quét τ theo các giá trị null_odds đã sắp xếp để F1 lớn nhất (cách làm của SQuAD v2) |
| `per_example_scores(...)` | Trả điểm theo từng câu, dùng cho bootstrap và phân tích lỗi |

### 4.2 `retrieval_metrics.py` (TV2)

| Hàm | Mô tả |
|---|---|
| `recall_at_k(run, qrels, ks)` | Tỉ lệ câu có đoạn đúng trong top-k |
| `mrr_at_k(run, qrels, k=10)` / `ndcg_at_k(run, qrels, k=10)` | Liên quan nhị phân |
| `answer_recall_at_k(run, corpus, references, ks)` | Đáp án đã chuẩn hóa là chuỗi con của một đoạn trong top-k (chỉ tính câu có đáp án) |
| `evaluate(run, qrels, ks, corpus=None, references=None)` | Gộp các hàm trên, kèm `latency_p50` và `latency_p95` (từ trường `latency_ms` của run); tách riêng tập câu có đáp án |

### 4.3 `rag_metrics.py` (TV3)

| Hàm | Mô tả |
|---|---|
| `contain(pred, golds)` | Một đáp án đã chuẩn hóa là chuỗi con của dự đoán đã chuẩn hóa |
| `refusal_metrics(outputs, references)` | Lớp dương là `is_impossible`; trả precision, recall, F1 và `false_refusal_rate` |
| `citation_accuracy(outputs, qrels)` | Trên câu có đáp án và không bị từ chối: `cited_pids` có chứa đoạn đúng |
| `refusal_scores(tp, fp, fn, tn)` | (Đã cài, E4.3) P/R/F1 từ chối và false refusal rate từ 4 ô đếm; trả `None` khi mẫu số bằng 0 (vd. mô hình không bao giờ từ chối) thay vì 0 như `evaluate_rag` |
| `refusal_breakdown(outputs, references, qrels)` | (Đã cài, E4.3) Cùng quy tắc từ chối/NoAns với `evaluate_rag`; thêm 4 ô đếm và tách false refusal theo truy hồi trúng/trượt gold pid |
| `refusal_counts_from_metrics(metrics)` | (Đã cài, E4.3) Suy ngược TP/FP từ recall và false_refusal_rate đã lưu khi không có file dự đoán; kiểm tra precision/F1 suy ra khớp số đã lưu |
| `compare_refusal_metrics(recomputed, stored)` | (Đã cài, E4.3) Đối chiếu số tính lại với JSON đã lưu, trả các khóa lệch |
| `evaluate(outputs, references, qrels)` | Trả EM/F1/Contain trên câu có đáp án, metric từ chối, trích dẫn, độ trễ (median, p95 cho phần truy hồi và phần sinh). Thêm `breakdown` theo (có/không đáp án) × (đoạn đúng có trong top-k hay không) |

### 4.4 `hallucination.py` (TV3)

| Hàm | Mô tả |
|---|---|
| `merge(annotation_files, key_files)` | Ghép nhãn với điều kiện qua `sample_id`; kiểm tra nhãn hợp lệ (6 nhãn) |
| `fleiss_kappa(matrix)` | **Nhóm tự cài** theo công thức Fleiss (1971); kiểm tra lại bằng thư viện (vd. statsmodels) trong test |
| `agreement(labels)` | Fleiss' κ trên 50 mẫu chung và Cohen's κ theo từng cặp (`sklearn.metrics.cohen_kappa_score`) |
| `adjudicate(labels)` | Chốt nhãn bằng đa số (ít nhất 2/3); đánh dấu các mẫu cần thảo luận |
| `rates(labels_by_condition)` | Phân bố nhãn, hallucination rate, unsupported rate theo từng điều kiện |
| `auto_judge(samples, method, cfg)` | `method="nli"`: premise là các đoạn, hypothesis là câu hỏi ghép câu trả lời, lấy xác suất entailment so với ngưỡng. `method="llm"`: LLM mở chấm theo rubric 3 mức, dùng greedy. Trả nhãn kèm điểm |
| `judge_agreement(auto, manual)` | Accuracy và Cohen's κ sau khi gộp về 3 lớp |
| *Đã cài cho E4.2* | `_rule_label` (từ chối → `tu_choi`, ngữ cảnh rỗng/closed-book → `khong_can_cu`, không qua mô hình); `split_context_passages`; `nli_entailment_scores(samples, model_id, premise="per_passage"\|"concat")` (per_passage: max entailment qua từng đoạn [i], chỉ cắt premise); `labels_from_scores`; `tune_threshold` (κ 3 lớp cao nhất, hòa thì gần 0,5); `build_llm_judge_messages`/`parse_llm_judge_output`/`llm_judge_levels(samples, generator)`/`labels_from_llm_levels(partial_as)` cho LLM-judge rubric 3 mức, prompt `judge_v1`; `evaluate_auto_judge` có thêm `confusion`; `judge_agreement_report` tách phần do mô hình chấm khỏi phần do quy tắc |
| `refusal_from_annotations(records)` | (Đã cài, E4.3) Ma trận từ chối theo điều kiện trên mẫu gán nhãn E4.1, nhãn vàng là `is_impossible`; đếm số mẫu lệch giữa `is_refusal(answer)` và nhãn tay `tu_choi_*` |

### 4.5 `error_analysis.py` (TV1, TV2)

| Hàm | Mô tả |
|---|---|
| `question_type(q)` | Luật theo từ để hỏi, **khớp theo cả âm tiết** (tránh nhầm "ai" trong "hai", "lại"): `ai` → PERSON; `khi nào`/`năm nào`/`bao giờ`/`thời gian nào` → TIME; `ở đâu`/`nơi nào` → LOCATION; `bao nhiêu`/`mấy` → NUMBER; `tại sao`/`vì sao` → WHY; `như thế nào`/`ra sao` → HOW; `gì`/`nào`/`là gì` → WHAT; còn lại → OTHER |
| `bucketize(values, edges)`, `bucket_label`, `bucket_order` | Chia nhóm nửa khoảng `[lo, hi)` theo độ dài đáp án hoặc ngữ cảnh (đơn vị âm tiết) |
| `build_rows(preds, refs)` | Một dòng mỗi câu: EM/F1 (từ `qa_metrics.per_example_scores`), loại câu hỏi, nhóm độ dài, kết cục |
| `outcome_of(...)` | Kết cục: `exact`, `partial` (lệch biên span), `wrong_span`, `false_empty` (trả rỗng sai), `hallucinated` (NoAns mà vẫn trả lời), `correct_empty` |
| `breakdown(rows, by, order)` | Bảng metric theo nhóm, kèm số câu HasAns/NoAns của nhóm |
| `qa_confusion(rows)` | Ma trận HasAns/NoAns × trả lời/rỗng, đếm theo kết cục, precision/recall của việc trả rỗng |
| `select_failures(rows, n, seed)` | Chọn ví dụ lỗi chia đều theo loại lỗi, xác định theo seed |
| `analyze(preds, refs)` | Chạy tất cả; trả `summary` (chỉ số tổng hợp, commit được) và `rows` (có văn bản ViQuAD, chỉ ghi vào outputs/) |
| `export_failures(run, qrels, n=50, seed)` | Xuất CSV các câu retrieval bị trượt top-10 để phân loại tay (TV2) |

### 4.6 `stats.py` (TV2)

| Hàm | Mô tả |
|---|---|
| `bootstrap_ci(scores, n=1000, alpha=0.05, seed=42)` | Khoảng tin cậy theo phân vị |
| `paired_bootstrap(scores_a, scores_b, n=1000, seed=42)` | Tỉ lệ số lần B ≥ A khi lấy mẫu lại; dùng để kết luận A có tốt hơn B một cách có ý nghĩa hay không |

### 4.7 Scripts

| Script | Việc làm | Đầu ra |
|---|---|---|
| `scripts/rag/eval_refusal.py --config configs/hallucination/E4.3_refusal.yaml` | E4.3: tính lại metric từ chối từ `outputs/rag/*/test.jsonl` (E3.8, E5.1×4), suy ngược từ JSON cho E3.2/E3.4/E3.5, đối chiếu và ghi lệch (không ghi đè JSON gốc); bảng phụ trên mẫu E4.1 | `results/hallucination/E4.3.json` |
| `scripts/rag/run_auto_judge.py --config configs/hallucination/E4.2_{nli,llm}.yaml` | E4.2: chấm NLI (CPU) hoặc LLM-judge (Kaggle, `notebooks/colab/run_e42_llm_judge.ipynb`); chọn ngưỡng/cách gộp trên 50 mẫu chung, báo κ trên phần còn lại; gộp vào khối `judges.<method>` | `results/hallucination/E4.2.json`, điểm từng mẫu ở `outputs/hallucination/E4.2/` |
| `scripts/eval/eval_hallucination.py` | `merge` → `agreement` → `adjudicate` → `rates` → (tùy chọn) `auto_judge` và `judge_agreement` | `results/hallucination/E4.1.json`, `E4.2.json`, `E4.3.json` |
| `scripts/eval/error_analysis.py --exp E1.3 [--split test]` | Phân tích lỗi QA từ `outputs/qa/<exp>/predictions_<split>.json` (RAG và ma trận "truy hồi × trả lời" chưa làm) | `results/qa/<exp>_breakdown.json` (số tổng hợp) và `outputs/qa/<exp>/failures_<split>.csv` (ví dụ lỗi có văn bản ViQuAD, KHÔNG commit) |
| `scripts/report/make_tables.py` | Đọc `results/*/E*.json`, sinh Bảng 2–5 ([04 §4](../04-thi-nghiem-va-danh-gia.md#4-bảng-và-hình-dự-kiến-trong-báo-cáo)) dạng LaTeX (booktabs) và CSV; in đậm giá trị tốt nhất mỗi cột; tỉ lệ để 1–2 chữ số thập phân; kết quả xác định | `results/tables/*.tex`, `*.csv` |
| `scripts/report/make_figures.py` | Hình 2–4: đường cong Recall@k, F1 theo loại câu hỏi, phân bố nhãn ảo giác. Xuất vector PDF cho báo cáo và PNG cho slide | `results/figures/*.pdf`, `*.png` |
| `notebooks/analysis/10_tv1_qa-error-analysis.ipynb` | Phân tích lỗi QA (E1.3 test, E1.6 và E1.5 val) bằng `error_analysis.analyze`; đối chiếu EM/F1 với `results/qa/*.json`; vẽ Hình 3 `qa_f1_by_question_type` và hình phụ `qa_outcomes_e1.6`. Output chỉ có số tổng hợp, không có văn bản ViQuAD | `results/figures/qa_*.pdf`, `*.png` |

## 5. Quy ước kết quả

- File kết quả theo [03 §3.10](../03-luong-du-lieu-va-giao-dien.md#310-file-kết-quả-resultsmoduleexp_idjson-mọi-người). **Tên metric phải thống nhất** đúng như ở mục 4, vì `make_tables` đọc theo tên.
- Tỉ lệ lưu ở thang **0–100**, 2 chữ số thập phân. CI để trong `ci95`.
- Mỗi file kết quả có một dòng tương ứng trong [results/README.md](../../results/README.md).
- Không sửa tay số liệu. Chạy lại thì ghi đè cả file và ghi chú vào sổ.

## 6. Lệnh chạy dự kiến

```bash
python scripts/qa/eval_qa.py --config configs/qa/xlmr_base.yaml --split test
python scripts/retrieval/eval_retrieval.py --config configs/retrieval/hybrid_rrf.yaml --split test
python scripts/rag/eval_rag.py --config configs/rag/rag_hybrid.yaml
python scripts/eval/eval_hallucination.py --annotations results/hallucination/annotations --method nli
python scripts/eval/error_analysis.py --exp E1.3
python scripts/report/make_tables.py && python scripts/report/make_figures.py
```

## 7. Kiểm thử

| Test | Ca kiểm thử chính |
|---|---|
| `test_qa_metrics.py` | "Hà Nội" so với "hà nội," cho EM = 1; "thủ đô Hà Nội" so với "Hà Nội" cho F1 = 0,667; dự đoán rỗng với câu không có đáp án cho EM = F1 = 1; "hoà" so với "hòa" là bằng nhau; nhiều đáp án gold thì lấy max; `find_best_threshold` trên ví dụ đồ chơi |
| `test_retrieval_metrics.py` | Run đồ chơi có Recall@1/5, MRR và nDCG tính tay; câu không có đoạn đúng trong top-k cho 0 |
| `test_rag_metrics.py` | `contain`; refusal P/R với 4 ca TP, FP, FN, TN; citation acc; `breakdown` đúng nhóm |
| `test_hallucination.py` | Fleiss' κ trên ma trận ví dụ có giá trị đã biết khớp với thư viện; `adjudicate` theo đa số; `merge` báo lỗi khi nhãn không hợp lệ |
| `test_refusal_metrics.py` | E4.3: 4 ô TP/FP/FN/TN, câu trả lời rỗng là từ chối, metric không xác định trả None, suy ngược khớp số E3.4 đã lưu, bảng phụ theo điều kiện |
| `test_auto_judge.py` | E4.2: tách đoạn, quy tắc từ chối/closed-book, chọn ngưỡng khi hòa, đọc nhãn LLM, LLM-judge với generator mock |
| `test_stats.py` | CI chứa giá trị trung bình; cố định seed thì kết quả lặp lại; paired bootstrap của A với chính A cho khoảng 0,5 |
| `test_error_analysis.py` | `question_type` không nhầm "ai" trong "hai"; biên của `bucketize` |

## 8. Lưu ý kỹ thuật

- **Một hàm chuẩn hóa cho mọi nơi.** QA, RAG và demo đều gọi `normalize_answer`, nếu không thì số liệu giữa các bảng không so sánh được.
- Metric của nhóm khác script SQuAD tiếng Anh (bỏ mạo từ...) nên **không so trực tiếp** với số liệu công bố nếu khác cách chuẩn hóa. Nếu có script đánh giá chính thức của ViQuAD/VLSP thì chạy thêm để đối chiếu và ghi rõ trong báo cáo.
- Contain dễ "trúng nhầm" khi đáp án rất ngắn (một chữ số, một từ). Báo cáo kèm F1 và phân tích riêng các ca đáp án ngắn.
- Bộ chấm LLM-judge có thiên lệch. Chỉ dùng để suy rộng khi κ với nhãn tay đủ cao, và nêu hạn chế trong báo cáo.

## 9. Definition of Done

- [ ] Metric QA và retrieval xong, có test (T1). Metric RAG xong (T2). Phần ảo giác, phân tích lỗi và thống kê xong (T3).
- [ ] Mọi kết quả trong báo cáo đều có file JSON và dòng trong sổ đăng ký; `make_tables` và `make_figures` sinh lại toàn bộ (T4).

## 10. Câu hỏi vấn đáp liên quan

EM khác F1 thế nào? Chuẩn hóa gồm gì? Recall@k, MRR và nDCG khác nhau ra sao? κ là gì và vì sao không dùng % đồng ý? Bootstrap CI tính thế nào? Contain sai ở đâu? (xem [07](../07-on-tap-van-dap.md))

## Retrieval tuần 3

RankingStats tính Recall/Hit@k (% truy vấn tìm được ít nhất một gold), MRR@10, nDCG@10, không báo latency=0 như một phép đo thật khi replay. E2.9/E2.10 chỉ val, config test không được chấp nhận để chọn best_trial. Trên quy chế, evaluate_articles gộp PID về doc_id+Điều, deduplicate trước cutoff; chỉ chấm 51 câu answerable. So sánh chunk không chọn tối ưu trên quyche_test. Curve test dùng baseline tuần 2 đã chốt, khác với lựa chọn val của ablation.

Trượt gold PID trên NoAns ViQuAD không nhất thiết là sai relevance của truy vấn đã biến đổi; bộ qrels đang trỏ về ngữ cảnh gốc có thể không còn phù hợp. Mẫu 50 lỗi có lý do theo từng nguồn, annotation_method ghi AI-assisted; không giả là nhãn người. Cờ chuỗi đáp án trong top-10 không chứng minh entailment và có thể khớp một phần từ; CSV có thêm whole-token flag để kiểm tra.
