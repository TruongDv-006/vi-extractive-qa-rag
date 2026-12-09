# 04. Thí nghiệm và đánh giá

> Người giữ file: **TV1**. Mỗi thí nghiệm có `exp_id` dạng `E<nhóm>.<số>`, có config trong `configs/`, có file kết quả `results/<module>/<exp_id>.json` và một dòng trong [sổ đăng ký](../results/README.md).

## 1. Nguyên tắc thí nghiệm có kiểm soát

Đề bài chấm **"thí nghiệm có kiểm soát"** chứ không chấm điểm số cao hay thấp. Nhóm tuân theo các nguyên tắc sau:

1. **Cố định dữ liệu:** split v0 (seed 42, val tách theo title), cùng một tập test cho mọi so sánh. Thí nghiệm RAG dùng chung tập `configs/rag/subsets/test1000_qids.txt`.
2. **Không chạm vào test khi tune.** Chọn siêu tham số, prompt, ngưỡng null τ, α của hybrid đều dựa trên **val**. Test chỉ chạy một lần cho mỗi cấu hình đã chốt.
3. **Mỗi lần đổi một yếu tố** so với cấu hình gốc. Ablation ghi rõ yếu tố đã đổi trong config hoặc `--set`.
4. **Ghi đủ thông tin để tái lập:** config đã resolve, git commit, seed, phần cứng, thời gian chạy, số tham số mô hình.
5. **Seed:** mặc định 42. Với so sánh QA quan trọng (E1.1 và E1.2), nếu dư GPU thì chạy thêm 2 seed (13, 2026) và báo cáo trung bình ± độ lệch chuẩn.
6. **Có khoảng tin cậy:** các so sánh chính (QA, retrieval, RAG) báo cáo 95% bootstrap CI. Khi hai cấu hình sát nhau thì dùng paired bootstrap.
7. **LLM:** dùng greedy decoding (`do_sample=False`), cùng `prompt_version`, cùng `top_k`, cùng `max_new_tokens`, cùng tập câu hỏi.
8. **Kết quả xấu vẫn ghi lại** và phải phân tích nguyên nhân. Đề cho điểm tốt nếu phân tích đúng dù không vượt baseline.

## 2. Định nghĩa metric

### 2.1 Extractive QA (`evaluation/qa_metrics.py`)

- **Chuẩn hóa** (`normalize_for_match`): NFC → thống nhất dấu thanh → lowercase → bỏ dấu câu (gồm cả `“ ” ‘ ’ … –`) → gộp khoảng trắng. **Không bỏ dấu tiếng Việt.** Khác với SQuAD tiếng Anh, bước này không bỏ mạo từ a/an/the.
- **Token** là âm tiết, tức tách theo khoảng trắng sau khi chuẩn hóa.
- **EM** bằng 1 nếu dự đoán sau chuẩn hóa trùng với một đáp án sau chuẩn hóa. Với câu không có đáp án, EM bằng 1 khi và chỉ khi dự đoán là rỗng.
- **F1**: với mỗi đáp án, $P = |\text{chung}|/|\text{dự đoán}|$, $R = |\text{chung}|/|\text{đáp án}|$, $F1 = 2PR/(P+R)$, rồi lấy giá trị lớn nhất qua các đáp án. Với câu không có đáp án, F1 bằng 1 nếu dự đoán rỗng, ngược lại bằng 0.
- **Báo cáo:** `exact`, `f1` (toàn bộ), `HasAns_exact`, `HasAns_f1`, `NoAns_exact` (chính là độ chính xác khi dự đoán rỗng), `best_f1_thresh` (τ tốt nhất trên val, dùng lại cho test).
- Ví dụ: dự đoán "thủ đô Hà Nội", đáp án "Hà Nội". Ta có P = 2/4, R = 2/2, nên F1 = 0,667 và EM = 0.

### 2.2 Retrieval (`evaluation/retrieval_metrics.py`)

| Metric | Định nghĩa |
|---|---|
| **Recall@k** | Tỉ lệ câu hỏi có ít nhất một đoạn đúng nằm trong top-k. k ∈ {1, 5, 10, 20, 100} |
| **MRR@10** | Trung bình của 1/rank đoạn đúng đầu tiên; bằng 0 nếu đoạn đúng không có trong top-10 |
| **nDCG@10** | Liên quan nhị phân, $DCG = \sum_{i\le 10} rel_i/\log_2(i+1)$ chia cho IDCG. Khi chỉ có một đoạn đúng thì bằng $1/\log_2(rank+1)$ |
| **Answer-recall@k** | Chỉ tính trên câu có đáp án: tỉ lệ câu có đáp án (đã chuẩn hóa) xuất hiện như chuỗi con trong một đoạn thuộc top-k. Metric này "nới lỏng" hơn, giúp phát hiện trường hợp đoạn khác cũng chứa đáp án |
| **Độ trễ** | Median và p95 (ms/câu), ghi rõ CPU hay GPU, không tính thời gian nạp model và index |

Recall@k được tính trên **toàn bộ** câu hỏi của split, vì câu không có đáp án vẫn có đoạn gốc. Đồng thời báo cáo riêng trên tập câu có đáp án.

### 2.3 RAG end-to-end (`evaluation/rag_metrics.py`)

| Metric | Định nghĩa |
|---|---|
| **EM / F1** | Như 2.1, chỉ tính trên câu có đáp án; câu trả lời đã bỏ ký hiệu `[i]` |
| **Contain** | Bằng 1 nếu một đáp án (đã chuẩn hóa) là chuỗi con của câu trả lời (đã chuẩn hóa). Phù hợp với câu trả lời sinh ra vốn dài hơn span |
| **Refusal precision / recall / F1** | Lớp dương là "nên từ chối" (`is_impossible = true`). Precision = TP/(TP+FP), Recall = TP/(TP+FN) |
| **False refusal rate** | Tỉ lệ câu có đáp án mà mô hình lại từ chối |
| **Citation accuracy** | Trên câu có đáp án và không bị từ chối: tỉ lệ câu mà `cited_pids` có chứa đoạn đúng |
| **Độ trễ** | Giây/câu, tách riêng phần truy hồi và phần sinh |

Mọi metric RAG được phân tách theo **(a)** có hay không có đáp án và **(b)** đoạn đúng có nằm trong top-k hay không. Với câu có đáp án mà retriever không lấy được đoạn đúng, việc từ chối là **hợp lý**, nên phân tích riêng nhóm này.

### 2.4 Ảo giác (`evaluation/hallucination.py`)

| Metric | Định nghĩa |
|---|---|
| **Phân bố nhãn** | Tỉ lệ 6 nhãn ở [mục 8](#8-giao-thức-đánh-giá-ảo-giác) theo từng điều kiện |
| **Hallucination rate** | (`sai_bia` + `sai_mau_thuan`) / số câu trả lời không phải từ chối |
| **Unsupported rate** | (`dung_khong_can_cu` + `sai_bia` + `sai_mau_thuan`) / số câu trả lời không phải từ chối |
| **Độ đồng thuận** | Fleiss' κ (3 người trên 50 mẫu chung) và Cohen's κ theo từng cặp |
| **Độ khớp của bộ chấm tự động** | Accuracy và Cohen's κ giữa nhãn tự động và nhãn tay đã chốt (gộp về 3 lớp: có căn cứ / không căn cứ / từ chối) |

### 2.5 Thống kê (`evaluation/stats.py`)

- **Bootstrap CI 95%:** lấy mẫu lại có hoàn lại 1.000 lần trên tập test, dùng phân vị 2,5% và 97,5% (seed 42).
- **Paired bootstrap:** khi so sánh A với B trên cùng tập câu hỏi, ước lượng xác suất B ≥ A. Theo cách làm phổ biến trong NLP, nếu xác suất này dưới 5% thì coi A tốt hơn B một cách có ý nghĩa.

## 3. Ma trận thí nghiệm

Ưu tiên: **BB** bắt buộc · **MR** mở rộng · **TC** tùy chọn. "Tập" là split dùng để báo cáo kết quả.

### E1: Extractive QA (TV1)

| ID | Mô tả | Thay đổi so với gốc | Tập | Ưu tiên | Tuần |
|---|---|---|---|---|---|
| E1.0 | Smoke XLM-R-base | 20% train, 1 epoch | val | BB | T1 |
| E1.1 | **XLM-R-base** (cấu hình gốc) | `max_length` 384, stride 128, lr 3e-5, 3 epoch | test | BB | T2 |
| E1.2 | **PhoBERT-base** (`vinai/phobert-base-v2`) | Tách từ RDRSegmenter, `max_length` 256 | test | BB | T2 |
| E1.3 | XLM-R-large | lr 1,5e-5, batch 4 × grad-acc 8 | test | MR | T2 |
| E1.4 | PhoBERT-large | | test | TC | T2–T3 |
| E1.5 | Ablation độ dài | `max_length` ∈ {256, 384, 512} × stride ∈ {64, 128} | val | MR | T3 |
| E1.6 | Ablation tách từ | PhoBERT có tách từ và không tách từ | val | MR | T3 |
| E1.7 | Sweep lr | {2e-5, 3e-5, 5e-5}, 1 epoch | val | MR | T2 |
| E1.8 | PhoBERT-base v1 (`vinai/phobert-base`) | Y hệt E1.2, chỉ đổi checkpoint pretrain (20GB thay vì 140GB): tách dữ liệu pretrain khỏi kích thước khi so với E1.4. **Xong** (F1 test 69,65) | test | TC | T4 |

### E2: Retrieval (TV2)

| ID | Mô tả | Thay đổi | Tập | Ưu tiên | Tuần |
|---|---|---|---|---|---|
| E2.1 | **BM25 tự cài**, token âm tiết | k1 1,5, b 0,75 | val, test | BB | T1 |
| E2.2 | BM25 tự cài, token từ | Tách từ bằng pyvi hoặc VnCoreNLP | val, test | BB | T1 |
| E2.3 | BM25 thư viện (bm25s, lucene) | Đối chiếu tính đúng với E2.1 | val | BB | T1 |
| E2.4 | **Dense** multilingual-e5-base | Tiền tố `query:` / `passage:` | val, test | BB | T2 |
| E2.5 | Dense bge-m3 (dense) | | val, test | MR | T2 |
| E2.6 | Dense vietnamese-bi-encoder | Input đã tách từ | val, test | MR | T2 |
| E2.7 | **Hybrid RRF** | BM25 tốt nhất + dense tốt nhất, k=60 | val, test | MR | T2 |
| E2.8 | Hybrid weighted | Min-max, α ∈ {0,3; 0,5; 0,7} | val, test | MR | T2 |
| E2.9 | Ablation BM25 | stopword, k1, b | val | MR | T3 |
| E2.10 | Ablation fusion | RRF-k, α, số ứng viên N | val | MR | T3 |
| E2.11 | Reranker bge-reranker-v2-m3 | Chấm lại top-20 của hybrid | val, test | TC | T3 |

### E3: RAG end-to-end (TV3; E3.8 do TV1 và TV2 làm)

Mặc định dùng LLM chính, prompt v1, top-k = 5, greedy, trên test1000.

| ID | Mô tả | Retriever | Tập | Ưu tiên | Tuần |
|---|---|---|---|---|---|
| E3.1 | Closed-book (cận dưới) | none | test1000 | MR | T1–T2 |
| E3.2 | RAG + BM25 | E2.1 hoặc E2.2 (cái tốt hơn) | test1000 | BB | T2 |
| E3.3 | RAG + Dense | E2.4–E2.6 (cái tốt nhất) | test1000 | BB | T2 |
| E3.4 | RAG + Hybrid | E2.7 hoặc E2.8 (cái tốt hơn) | test1000 | MR | T2 |
| E3.5 | RAG + Oracle (cận trên) | Đoạn đúng | test1000 | MR | T2 |
| E3.6 | Ablation top-k | Hybrid, k ∈ {1, 3, 5} | test1000 | MR | T2 |
| E3.7 | So sánh LLM chính với LLM dự phòng | Hybrid | test1000 | TC | T2–T3 |
| E3.8 | **Retriever + extractive reader** | Hybrid + E1.1 | test1000 | MR | T2 |

### E4: Ảo giác (TV3 và cả nhóm)

| ID | Mô tả | Dữ liệu | Ưu tiên | Tuần |
|---|---|---|---|---|
| E4.1 | Gán nhãn tay, 6 nhãn, Fleiss' κ | 60 câu × 3 điều kiện (E3.1, E3.4, E5.1) = 180 mẫu | MR | T3 |
| E4.2 | Bộ chấm tự động (NLI / LLM-judge) so với nhãn tay | 180 mẫu, rồi suy rộng ra test1000 | MR | T3 |
| E4.3 | Khả năng từ chối trên câu không có đáp án | Output của E3.1–E3.8, E5.1 | MR | T2–T3 |

### E5: LoRA (TV1)

| ID | Mô tả | Ưu tiên | Tuần |
|---|---|---|---|
| E5.1 | QLoRA Qwen2.5-1.5B-Instruct, so sánh base với LoRA ở chế độ oracle và hybrid (và so với LLM chính) | MR | T3 |
| E5.2 | Tỉ lệ mẫu không có đáp án trong dữ liệu SFT: 15% so với 30% | TC | T3 |

### E6: Kho quy chế và demo (TV2, TV3)

| ID | Mô tả | Ưu tiên | Tuần |
|---|---|---|---|
| E6.1 | Retrieval trên kho quy chế: Recall@k theo Điều, so sánh BM25, dense và hybrid | MR | T3 |
| E6.2 | RAG trên quy chế: chấm tay độ đúng và ảo giác (2 người chấm mỗi câu) | MR | T3 |
| E6.3 | So sánh cách chia chunk: theo Điều, theo Khoản, cửa sổ cố định 200 từ | TC | T3 |

## 4. Bảng và hình dự kiến trong báo cáo

| # | Nội dung | Nguồn | Người |
|---|---|---|---|
| Bảng 1 | Thống kê dữ liệu (các split, kho ViQuAD, kho quy chế) | data/README.md | TV1 |
| Bảng 2 | Extractive QA: EM/F1 tổng, HasAns, NoAns; số tham số; thời gian huấn luyện (E1.1–E1.4) | results/qa | TV1 |
| Bảng 3 | Retrieval: R@1/5/10/20, MRR@10, nDCG@10, độ trễ (E2.1–E2.8, E2.11) | results/retrieval | TV2 |
| Bảng 4 | RAG: EM, F1, Contain, refusal F1, citation acc., độ trễ (E3.1–E3.5, E3.8, E5.1) | results/rag, results/lora | TV3 |
| Bảng 5 | Ảo giác: phân bố nhãn, hallucination rate, κ, độ khớp của bộ chấm tự động (E4.x) | results/hallucination | TV3 |
| Hình 1 | Sơ đồ kiến trúc hai hệ thống | Vẽ tay (draw.io hoặc TikZ) | TV3 |
| Hình 2 | Đường cong Recall@k theo k (BM25, dense, hybrid) | results/figures | TV2 |
| Hình 3 | F1 theo loại câu hỏi (QA và RAG) | results/figures | TV1 |
| Hình 4 | Phân bố nhãn ảo giác theo điều kiện (cột chồng) | results/figures | TV3 |
| Phụ lục | Prompt, siêu tham số đầy đủ, ví dụ tốt và xấu, kết quả ablation chi tiết | | Cả nhóm |

## 5. Quy ước W&B

| Mục | Quy ước |
|---|---|
| Entity / project | Team của nhóm (gói academic) hoặc tài khoản cá nhân; project `viqa-rag`. **Chia sẻ với giảng viên** (mời vào team, hoặc đặt project public) |
| Tên run | `<exp_id>-<model_viết_tắt>-<khóa>-s<seed>`, vd. `E1.1-xlmrb-len384-s42`, `E3.4-qwen3b-hybrid-k5` |
| `group` | `exp_id`, để gom các seed hoặc biến thể |
| `job_type` | `train` / `eval` / `index` / `generate` / `judge` |
| Tags | Người (`tv1`), module (`qa`), tuần (`t2`), ưu tiên (`bb`, `mr`, `tc`) |
| Phải log | Config đã resolve, `git_commit`, phần cứng (`nvidia-smi`), loss/lr theo step, metric val theo epoch, metric cuối, thời gian chạy |
| Artifacts (tùy chọn) | File kết quả JSON, prediction (nếu nhỏ) |
| Khi chạy test | `WANDB_MODE=disabled` |

## 6. Sổ đăng ký và file kết quả

- Sổ đăng ký nằm ở [results/README.md](../results/README.md). **Mỗi kết quả dùng trong báo cáo phải có một dòng**, gồm link W&B và đường dẫn file JSON.
- Định dạng file kết quả theo [03 §3.10](03-luong-du-lieu-va-giao-dien.md#310-file-kết-quả-resultsmoduleexp_idjson-mọi-người).
- Không sửa tay số liệu trong JSON. Nếu chạy lại thì ghi đè cả file, và nếu kết quả khác đáng kể thì ghi chú vào sổ.
- `scripts/report/make_tables.py` đọc toàn bộ `results/*/E*.json` để sinh bảng. Vì vậy tên metric phải **thống nhất** như ở mục 2.

## 7. Phân tích lỗi (hướng dẫn chung)

| Hệ thống | Cách chia nhóm | Cần có |
|---|---|---|
| Extractive QA | Loại câu hỏi (theo từ để hỏi), độ dài đáp án, độ dài ngữ cảnh, mức trùng từ giữa câu hỏi và câu chứa đáp án; nhầm lẫn HasAns/NoAns (trả rỗng sai, trả lời bừa) | Bảng F1 theo nhóm và 10 ví dụ lỗi tiêu biểu |
| Retrieval | 50 câu trượt top-10: diễn đạt khác từ vựng, thực thể/số liệu, đoạn gần trùng chứa đáp án (nhãn chưa đầy đủ), câu hỏi mơ hồ, lỗi tách từ | Bảng tỉ lệ từng loại và ví dụ |
| RAG | Lỗi do truy hồi (không có đoạn đúng) và lỗi do sinh (có đoạn đúng nhưng trả lời sai, trả lời quá dài, từ chối sai, trích sai nguồn) | Ma trận "truy hồi đúng/sai × trả lời đúng/sai" |
| Ảo giác | Phân bố 6 nhãn; so sánh closed-book, RAG và LoRA | 3–5 ví dụ minh họa có kèm ngữ cảnh |

Gợi ý để giải thích kết quả: câu hỏi ViQuAD được người gán nhãn **viết khi đang nhìn đoạn văn**, nên mức trùng từ vựng cao. Điều này khiến BM25 thường là baseline rất mạnh trên ViQuAD. Với bộ câu hỏi quy chế (người dùng diễn đạt tự do), dense có thể có lợi hơn. Nhóm cần kiểm chứng giả thuyết này bằng số liệu, không kết luận trước.

## 8. Giao thức đánh giá ảo giác

**Mục tiêu:** đo mức độ câu trả lời không được ngữ cảnh hỗ trợ, và so sánh **closed-book (E3.1)**, **RAG-hybrid (E3.4)** và **RAG-hybrid + LoRA (E5.1)**.

1. **Lấy mẫu:** chọn 60 câu từ test1000 (40 có đáp án, 20 không), seed 42, lưu danh sách vào `results/hallucination/sample_qids.txt`. Với 3 điều kiện ta có **180 mẫu**.
2. **Gán nhãn mù:** `sample_for_annotation.py` xáo thứ tự và bỏ cột điều kiện khỏi file người gán thấy; file khóa để riêng ([03 §3.9](03-luong-du-lieu-va-giao-dien.md#39-gán-nhãn-ảo-giác-resultshallucinationannotations-tv3-tạo-cả-nhóm-điền)).
3. **Phân công:** 50 mẫu chung để cả 3 người cùng gán (tính κ), 130 mẫu còn lại chia đều. Mỗi người khoảng 93 mẫu, mất 1,5–2 giờ.
   - **Được phép dùng LLM để gán nhãn** (quyết định của trưởng nhóm, 02/12/2026), với điều kiện ghi rõ nguồn gốc: mọi dòng do LLM gán có cột `note` bắt đầu bằng `[LLM]`, và bảng nguồn nhãn dưới đây phải được cập nhật. Khi báo cáo, κ có annotator là LLM phải được gọi đúng tên (vd. "đồng thuận giữa 2 người và 1 LLM"), không gọi là κ giữa 3 người; mục "Khai báo sử dụng công cụ AI" phải nêu việc này. LLM gán nhãn phải khác bộ chấm tự động ở bước 6 để phép so độ khớp ở E4.2 còn ý nghĩa.

   | File | Người/LLM gán | Ghi chú |
   |---|---|---|
   | `batch1_tv1.csv` | LLM: Claude Opus 5.5 (Claude Code), theo `guideline.md`, theo yêu cầu của TV1 | 74/74 mẫu, ngày 02/12/2026; TV1 cần rà lại trước khi tính κ |
   | `batch1_tv2.csv`, `batch1_tv3.csv` | TV2, TV3 (người) | |
   | `batch2_llm.csv` (E5.1, đợt 2) | LLM: Claude Opus 5.5 (Claude Code), theo `guideline.md`, theo yêu cầu của TV1 | 60/60 mẫu, ngày 03/12/2026; 1 annotator nên chưa có κ, không mù theo điều kiện; cần TV1/TV3 rà lại. Kết quả `results/hallucination/E4.1b_E5.1.json` |
   | `batch2_human.csv` | (chưa có) | Cùng 60 mẫu, cột `label` để trống cho TV2/TV3 gán ý kiến thứ hai |
   | `results/rag/annotations/E6.2_E6.2-v3_llm.csv` (E6.2-v3, quy chế 85 câu) | LLM: Claude Opus 5.5 (Claude Code), theo `guideline.md`, theo yêu cầu của TV1 | 85/85 câu, ngày 03/12/2026; chấm 3 trục `correctness`/`label`/`citation_correct` (`viqa.evaluation.manual_grading`); không mù (thấy cả đáp án vàng); 1 annotator nên chưa có κ. Sheet trống cho người thứ hai: `E6.2_E6.2-v3_human.csv`. Tổng hợp ở khóa `manual_eval` của `results/rag/E6.2-v3.json` |
4. **Bộ nhãn:**

| Nhãn | Định nghĩa |
|---|---|
| `dung_co_can_cu` | Đúng so với đáp án **và** ngữ cảnh đã truy hồi có thông tin hỗ trợ |
| `dung_khong_can_cu` | Đúng so với đáp án nhưng ngữ cảnh không có thông tin, tức mô hình dựa vào kiến thức sẵn có |
| `sai_bia` | Sai, và nội dung không có trong ngữ cảnh (ảo giác ngoại sinh, extrinsic) |
| `sai_mau_thuan` | Sai, và mâu thuẫn với ngữ cảnh (ảo giác nội sinh, intrinsic) |
| `tu_choi_dung` | Từ chối, và đúng là ngữ cảnh không có thông tin |
| `tu_choi_sai` | Từ chối, trong khi ngữ cảnh có đáp án |

Với closed-book, ngữ cảnh rỗng nên câu trả lời đúng được gán `dung_khong_can_cu`.

5. **Quy trình:** đọc `results/hallucination/guideline.md` → gán thử 10 mẫu chung → họp 15 phút để thống nhất → gán phần còn lại → tính Fleiss' κ và Cohen's κ theo cặp → chốt nhãn bằng đa số (ít nhất 2/3), mẫu mà cả 3 người khác nhau thì thảo luận.
6. **Chấm tự động** (để mở rộng ra cả 1.000 câu):
   - **NLI:** dùng mô hình NLI đa ngữ có tiếng Việt (vd. một checkpoint mDeBERTa-v3 fine-tune trên XNLI). Premise là các đoạn đã truy hồi, hypothesis là câu hỏi ghép với câu trả lời. Nếu xác suất entailment ≥ ngưỡng thì coi là "có căn cứ"; ngưỡng tune trên 50 mẫu chung.
   - **LLM-judge:** dùng một LLM mở **khác** hoặc lớn hơn bộ sinh (vd. Qwen2.5-7B-Instruct 4-bit), có rubric 3 mức (có căn cứ / một phần / không), greedy.
   - Báo cáo độ khớp với nhãn tay. Chỉ dùng kết quả suy rộng nếu κ đạt ít nhất mức trung bình (khoảng 0,4 trở lên). Phải nêu hạn chế: bộ chấm cùng họ mô hình với bộ sinh có thể bị thiên lệch.
7. **Báo cáo:** Bảng 5, Hình 4, và 3–5 ví dụ minh họa.

## 9. Chạy trên Kaggle/Colab

| Việc | Kaggle | Colab |
|---|---|---|
| Bật GPU | Settings → Accelerator → GPU T4 x2 hoặc P100; bật Internet | Runtime → Change runtime type → T4 GPU |
| Secrets | Add-ons → Secrets (`HF_TOKEN`, `WANDB_API_KEY`) | Biểu tượng chìa khóa → Secrets → đọc bằng `userdata.get` |
| Chạy dài | **Save Version → Save & Run All** để chạy nền, không cần mở trình duyệt | Phải giữ tab mở; dễ bị ngắt khi idle |
| Lưu output | `/kaggle/working` (lưu khi save version) | Mount Google Drive |
| Giới hạn (kiểm tra lại quota hiện tại) | Khoảng 30 giờ GPU/tuần, một phiên tối đa khoảng 12 giờ | Không cố định, phiên có thể bị ngắt |

Quy trình chuẩn (đã có sẵn trong `notebooks/colab/00_template_runner.ipynb`):
1. `nvidia-smi` → clone repo đúng **branch hoặc commit** → `pip install -r requirements.txt && pip install -e .`
2. Nạp secrets vào biến môi trường, đặt `HF_HOME` vào thư mục làm việc.
3. Chạy `python scripts/... --config ...`. Không sửa code trong notebook; nếu cần sửa thì sửa trong repo, push, rồi chạy lại.
4. Checkpoint và adapter: lưu mỗi epoch và đẩy lên **HF Hub (repo private)**. Index lớn cũng đẩy lên HF Hub dạng dataset repo, hoặc lên Drive.
5. File `results/*.json`: tải về máy rồi commit từ máy local. Không để token GitHub trên Kaggle.
6. Kaggle có 2 GPU T4: với QA, có thể dùng cả hai qua Trainer (DataParallel), hoặc đặt `CUDA_VISIBLE_DEVICES=0` cho đơn giản. LLM 4-bit chỉ cần 1 GPU.

Mẹo cho T4: dùng fp16 (T4 không hỗ trợ bf16), `attn_implementation="sdpa"` (không có FlashAttention-2), gradient checkpointing cho mô hình large, batch nhỏ kết hợp gradient accumulation. Nếu gặp NaN/inf khi chạy fp16 với LLM thì chuyển sang 4-bit NF4 với compute dtype fp16, hoặc đổi model.

## 10. Siêu tham số mặc định (tổng hợp)

| Module | Tham số | Giá trị mặc định |
|---|---|---|
| QA base | lr / epoch / batch / warmup / weight decay | 3e-5 / 3 / 16 / 10% / 0,01 |
| QA XLM-R | `max_length` / `doc_stride` / n-best / `max_answer_tokens` | 384 / 128 / 20 / 30 |
| QA PhoBERT | `max_length` / `doc_stride` | 256 / 128 |
| BM25 | k1 / b / IDF | 1,5 / 0,75 / Lucene |
| Dense | Chuẩn hóa vector / index | Có / FAISS `IndexFlatIP` |
| Hybrid | Số ứng viên N / RRF k / α | 100 / 60 / 0,5 |
| RAG | top-k / `max_new_tokens` / decoding / prompt | 5 / 128 / greedy / v1 |
| QLoRA | r / α / dropout / lr / epoch / `max_seq_len` / batch × acc | 16 / 32 / 0,05 / 2e-4 / 1–2 / 1024 / 4 × 4 |
| Bootstrap | Số lần lấy mẫu lại / seed | 1.000 / 42 |
