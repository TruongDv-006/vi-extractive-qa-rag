# results/: kết quả nhỏ được commit và sổ đăng ký thí nghiệm

Thư mục này chỉ chứa file **nhỏ** (dưới 5 MB mỗi file): metric dạng JSON/CSV, bảng LaTeX, hình, nhãn gán tay. Checkpoint, index và prediction đầy đủ để ở `outputs/` (đã gitignore) hoặc trên HF Hub/Drive, rồi ghi link vào bảng bên dưới.
Định dạng file kết quả và các quy ước: [docs/04-thi-nghiem-va-danh-gia.md](../docs/04-thi-nghiem-va-danh-gia.md).

| Thư mục | Nội dung |
|---|---|
| `qa/` | `E1.x.json`: EM/F1 (tổng, HasAns, NoAns), ngưỡng null, thời gian huấn luyện |
| `retrieval/` | `E2.x.json`: Recall@k, MRR@10, nDCG@10, độ trễ |
| `rag/` | `E3.x.json`, `E6.x.json`, `llm_smoke_test.md`: EM/F1/Contain, tỉ lệ từ chối, độ chính xác trích nguồn |
| `lora/` | `E5.x.json`: so sánh base với LoRA |
| `hallucination/` | `guideline.md`, `annotations/*.csv` (nhãn tay), `E4.x.json` |
| `figures/` | Hình cho báo cáo (PDF/PNG), sinh bởi `scripts/report/make_figures.py` |
| `tables/` | Bảng LaTeX/CSV, sinh bởi `scripts/report/make_tables.py` |

## Sổ đăng ký thí nghiệm

Mỗi lần chạy có kết quả đưa vào báo cáo phải có một dòng ở đây. Trạng thái: `chưa` / `đang` / `xong` / `bỏ`.

| exp_id | Mô tả | Người | Tuần | Config | Trạng thái | Metric chính | W&B / link | File kết quả |
|---|---|---|---|---|---|---|---|---|
| E1.0 | Smoke XLM-R-base, 20% train, 1 epoch | TV1 | T1 | `qa/xlmr_base.yaml` + `--set` | xong | F1 (val) = 35,61 (EM 33,42; HasAns F1 11,10; NoAns 85,59). Chỉ kiểm tra pipeline: gần bằng baseline luôn trả rỗng (32,91) | W&B tắt (Kaggle T4, 2,7 phút, commit `04ac678`) | `qa/E1.0.json` |
| E1.1 | XLM-R-base, huấn luyện đầy đủ | TV1 | T2 | `qa/xlmr_base.yaml` | xong | **Test: F1 = 62,59, EM 53,46** (HasAns F1 65,22; NoAns 56,59), τ = 0,27 tune trên val (val F1 = 64,37). Baseline luôn trả rỗng trên test: 30,44 | [W&B](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/ulhnepmg) · [HF checkpoint](https://huggingface.co/truongdinh/viqa-xlmr-base-E1.1) (Kaggle T4, train 33,2 phút, commit `d90bf28`; eval commit `01d22bb`) | `qa/E1.1.json` |
| E1.2 | PhoBERT-base (tách từ RDRSegmenter) | TV1 | T2 | `qa/phobert_base.yaml` | xong | **Test: F1 = 70,88, EM 60,88** (HasAns F1 73,59; NoAns 64,69), τ = −0,31 tune trên val (val F1 = 70,58). Hơn XLM-R-base (E1.1) 8,3 F1 | [W&B](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/thtlcs7h) · [HF checkpoint](https://huggingface.co/truongdinh/viqa-phobert-base-E1.2) (Kaggle T4, train 21,5 phút, commit `1a34781`) | `qa/E1.2.json` |
| E1.3 | XLM-R-large | TV1 | T2 | `qa/xlmr_large.yaml` | xong | **Test: F1 = 72,07, EM 62,51** (HasAns F1 72,32; NoAns 71,49), τ = −1,28 tune trên val (val F1 = 74,59). Tốt nhất trong E1.1–E1.4; lr 1,5e-5, 2 epoch, val F1 vẫn tăng ở epoch 2 | [W&B](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/j2ua73rg) · [HF checkpoint](https://huggingface.co/truongdinh/viqa-xlmr-large-E1.3) (Kaggle T4, train 89,5 phút, chạy song song với E1.4, commit `cae7a3e`) | `qa/E1.3.json` |
| E1.4 | PhoBERT-large (tùy chọn) | TV1 | T2–T3 | `qa/phobert_large.yaml` | xong | **Test: F1 = 69,36, EM 59,02** (HasAns F1 69,85; NoAns 68,22), τ = −1,47 tune trên val (val F1 = 70,42). Thấp hơn PhoBERT-base-v2 (E1.2) 1,5 F1; lr 1,5e-5, 2 epoch, val F1 vẫn tăng ở epoch 2 | [W&B](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/8b72ewa5) · [HF checkpoint](https://huggingface.co/truongdinh/viqa-phobert-large-E1.4) (Kaggle T4, train 64,2 phút, chạy song song với E1.3, commit `cae7a3e`) | `qa/E1.4.json` |
| E1.5 | Ablation max_length / doc_stride | TV1 | T3 | `qa/xlmr_base.yaml` + `--set` | xong | **Val (1 epoch, XLM-R-base): 384 × 128 tốt nhất, F1 = 55,22** (chính là cấu hình mặc định; khớp E1.7-lr3e-5 = 55,10). Cả 6 cấu hình chỉ trong khoảng 54,30–55,22. Đánh đổi rõ: max_length và stride lớn hơn thì HasAns F1 tăng (256×128: 59,69 → 512×128: 66,33) nhưng NoAns giảm (43,74 → 29,77) | W&B: [256×64](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/5bbouaxr) · [256×128](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/inevn0ep) · [384×64](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/d2gztaey) · [384×128](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/25gdn7l3) · [512×64](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/67qfzn65) · [512×128](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/plweusxm) (Kaggle T4 x2 song song, 11–15 phút/lần, commit `a565e01`) | `qa/E1.5.json` |
| E1.6 | PhoBERT có và không tách từ | TV1 | T3 | `qa/phobert_base.yaml` + `--set` | xong | **Val (cấu hình E1.2, 3 epoch): có tách từ F1 = 70,90, không tách từ 66,44 (−4,46)**. Gần như toàn bộ chênh lệch nằm ở NoAns (75,67 so với 63,50); HasAns F1 gần như bằng nhau (68,57 so với 67,89). Lần chạy có tách từ tái lập E1.2 (val 70,58) | W&B: [vncorenlp](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/4r7e9mdo) · [syllable](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/5x19wlog) (Kaggle T4 x2 song song, 24,5 và 25,5 phút, commit `a565e01`) | `qa/E1.6.json` |
| E1.7 | Sweep learning rate {2e-5, 3e-5, 5e-5} | TV1 | T2 | `qa/xlmr_base.yaml` + `--set` | xong | **Val (1 epoch, XLM-R-base): lr 3e-5 tốt nhất, F1 = 55,10** (2e-5: 53,35; 5e-5: 54,87). lr 5e-5 có HasAns F1 cao nhất (68,80) nhưng NoAns thấp nhất (26,49). Xác nhận lr 3e-5 đã dùng cho E1.1/E1.2 | W&B: [2e-5](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/0kl2tway) · [3e-5](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/r3n7vaij) · [5e-5](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/gnswvvj6) (Kaggle T4, khoảng 11,5 phút/lần, commit `3f4e502`) | `qa/E1.7.json` |
| E1.8 | PhoBERT-base v1, cấu hình E1.2 (tách dữ liệu pretrain khỏi kích thước) | TV1 | T4 | `qa/phobert_base_v1.yaml` | xong | **Test: EM 59,57, F1 69,65** (HasAns F1 71,75, NoAns 64,86; τ = −1,875 chọn trên val, val F1 70,34). Thấp hơn E1.2 (v2) 1,23 F1 | [W&B](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/2332onzp) (Kaggle T4, 21,8 phút, commit `2ceacd3`) | `qa/E1.8.json` |
| E2.1 | BM25 tự cài, token âm tiết | TV2 | T1 | `retrieval/bm25_syllable.yaml` | xong | R@k, MRR@10 | | `retrieval/E2.1.json` |
| E2.2 | BM25 tự cài, token từ (đã tách từ) | TV2 | T1 | `retrieval/bm25_word.yaml` | xong | R@k, MRR@10 | | `retrieval/E2.2.json` |
| E2.3 | BM25 thư viện (đối chiếu tính đúng) | TV2 | T1 | `retrieval/bm25_syllable.yaml` + `--set` | xong | R@k | | `retrieval/E2.3.json` |
| E2.4 | Dense multilingual-e5-base | TV2 | T2 | `retrieval/dense_me5_base.yaml` | xong | Val R@10=89,38; test R@10=89,70, MRR@10=71,92 | Kaggle CUDA; ZIP đã kiểm chứng 26/11/2026 | `retrieval/E2.4.json`, `retrieval/E2.4_test.json` |
| E2.5 | Dense bge-m3 | TV2 | T2 | `retrieval/dense_bge_m3.yaml` | xong | Val R@10=89,44; test R@10=89,01, MRR@10=71,41 | Kaggle CUDA; ZIP đã kiểm chứng 26/11/2026 | `retrieval/E2.5.json`, `retrieval/E2.5_test.json` |
| E2.6 | Dense vietnamese-bi-encoder | TV2 | T2 | `retrieval/dense_vi_biencoder.yaml` | xong | Val R@10=77,34; test R@10=75,49, MRR@10=56,89 | Kaggle CUDA; ZIP đã kiểm chứng 26/11/2026 | `retrieval/E2.6.json`, `retrieval/E2.6_test.json` |
| E2.7 | Hybrid RRF | TV2 | T2 | `retrieval/hybrid_rrf.yaml` | xong | Val R@10=94,63; test R@10=93,21, MRR@10=78,08 | Kaggle CUDA; ZIP đã kiểm chứng 26/11/2026 | `retrieval/E2.7.json`, `retrieval/E2.7_test.json` |
| E2.8 | Hybrid weighted (α) | TV2 | T2 | `retrieval/hybrid_weighted.yaml` | xong | Val R@10=96,22; test R@10=94,55, MRR@10=81,61 | Kaggle CUDA; ZIP đã kiểm chứng 26/11/2026 | `retrieval/E2.8.json`, `retrieval/E2.8_test.json` |
| E2.9 | Ablation BM25 (stopword, k1, b) | TV2 | T3 | `retrieval/bm25_*.yaml` + `--set` | xong | Val R@10=92,96; k1=0,9, b=0,75, stopword=True | | `retrieval/E2.9.json` |
| E2.10 | Ablation fusion (RRF-k, α, số ứng viên) | TV2 | T3 | `retrieval/hybrid_*.yaml` + `--set` | xong | Val R@10=96,37; RRF-k=10, N=100 | | `retrieval/E2.10.json` |
| E2.11 | Reranker bge-reranker-v2-m3 trên top-20 (tùy chọn) | TV2 | T3 | `retrieval/rerank_bge.yaml` | chưa | R@5, MRR@10 | | `retrieval/E2.11.json` |
| E3.1 | LLM closed-book (không truy hồi) | TV3 | T1–T2 | `rag/closed_book.yaml` | chưa | EM/F1, Contain | | `rag/E3.1.json` |
| E3.2 | RAG + BM25 | TV3 | T2 | `rag/rag_bm25.yaml` | chưa | EM/F1, Contain | | `rag/E3.2.json` |
| E3.3 | RAG + Dense (tốt nhất) | TV3 | T2 | `rag/rag_dense.yaml` | chưa | EM/F1, Contain | | `rag/E3.3.json` |
| E3.4 | RAG + Hybrid (tốt nhất) | TV3 | T2 | `rag/rag_hybrid.yaml` | chưa | EM/F1, Contain | | `rag/E3.4.json` |
| E3.5 | RAG + Oracle (đoạn đúng, làm cận trên) | TV3 | T2 | `rag/rag_oracle.yaml` | chưa | EM/F1, Contain | | `rag/E3.5.json` |
| E3.6 | Ablation top-k {1, 3, 5} | TV3 | T2 | `rag/rag_hybrid.yaml` + `--set` | chưa | F1, Contain | | `rag/E3.6.json` |
| E3.7 | LLM chính so với LLM dự phòng (tùy chọn) | TV3 | T2–T3 | `rag/rag_hybrid.yaml` + `--set` | chưa | F1, Contain | | `rag/E3.7.json` |
| E3.8 | Retriever + extractive reader | TV1, TV2 | T2 | `rag/reader_hybrid.yaml` | xong | **Test1000: F1 = 63,72, EM 54,50** (HasAns F1 65,68; NoAns 59,21; refusal F1 59,90; trích nguồn đúng 71,84%). Hybrid RRF (BM25 từ + e5-base) top-5 + reader XLM-R-large (E1.3, τ từ val). Retriever trúng: F1 71,47; trượt: 9,48. Độ trễ 133 ms/câu | Kaggle T4; reader [HF](https://huggingface.co/truongdinh/viqa-xlmr-large-E1.3) | `rag/E3.8.json` |
| E4.1 | Gán nhãn ảo giác bằng tay (120 mẫu, κ) | TV3 + cả nhóm | T3 | — | xong | **120 mẫu (60 E3.1 closed-book + 60 E3.4 hybrid), 6 nhãn; 50 mẫu chung cho 3 người: Fleiss κ = 0,948** (Cohen TV1–TV2 0,922; TV1–TV3 1,000; TV2–TV3 0,922). Tỉ lệ ảo giác (bịa + mâu thuẫn / câu không từ chối): **E3.1 68,42%, E3.4 31,25%**, gộp 41,79%. Không căn cứ: E3.1 100%, E3.4 33,33%. Từ chối đúng: E3.1 39,02%, E3.4 58,33%. Lỗi chính của E3.4 là mâu thuẫn ngữ cảnh (14/60) | Nhãn gộp ở `hallucination/merged_annotations.jsonl`; nhãn TV1 do LLM gán theo quyết định TV1 (docs/04 §8), nên κ có liên quan TV1 cần diễn giải thận trọng | `hallucination/E4.1.json` |
| E4.2 | Bộ chấm tự động (NLI / LLM-judge) so với nhãn tay | TV3 | T3 | — | chưa | Độ khớp, κ | | `hallucination/E4.2.json` |
| E4.3 | Khả năng từ chối trên câu không có đáp án | TV3 | T2–T3 | (dùng output E3.x) | chưa | Refusal P/R/F1 | | `hallucination/E4.3.json` |
| E5.1 | QLoRA Qwen2.5-1.5B-Instruct: base vs LoRA | TV1 | T3 | `lora/qwen2.5-1.5b_qlora.yaml`, `rag/rag_hybrid_lora.yaml` | xong | **Test1000, hybrid: F1 31,43 → 49,67 (+18,24)**, EM 12,6 → 41,3, trích nguồn đúng 22,84 → 49,71, refusal F1 22,74 → 53,81. **Oracle: F1 41,68 → 63,60 (+21,92)**, trích nguồn 53,3 → 83,19. Phần lớn mức tăng ở hybrid đến từ việc biết từ chối (NoAns 14,47 → 69,74), HasAns F1 chỉ +2,06; đổi lại từ chối sai tăng 5,6% → 39,08%. Train 1 epoch, 494 bước, loss 0,200, eval_loss tốt nhất 0,164 | [W&B](https://wandb.ai/truongdinh06-i-h-c-qu-c-gia-tp-hcm/viqa-rag/runs/hwawezkb) · [HF adapter](https://huggingface.co/truongdinh/viqa-qwen2.5-1.5b-qlora-E5.1) (Kaggle T4 x2: train GPU 0, 253,4 phút; eval base chạy song song trên GPU 1; transformers 5.20.2, peft 0.21.2; commit `ba5ea2e`) | `lora/E5.1.json` (gộp bằng `scripts/lora/compare_base_lora.py`), `lora/E5.1-{base,lora}-{hybrid,oracle}.json`, `lora/E5.1_train.json` |
| E5.2 | Tỉ lệ mẫu không có đáp án trong SFT (tùy chọn) | TV1 | T3 | `lora/...` + `--set` | chưa | F1, từ chối đúng | | `lora/E5.2.json` |
| E6.1 | Retrieval trên kho quy chế | TV2 | T3 | `retrieval/*.yaml` + `--set corpus=quyche` | **xong (85 câu)**: đủ BM25/BGE/hybrid | 85 câu (v3), R@1 BM25/BGE/hybrid=87,50/91,67/95,83%, MRR@10=92,65/94,38/97,45%, R@10 đều 100% trên 72 HasAns. Snapshot 60 câu giữ riêng | | `retrieval/E6.1.json` (v3), `retrieval/E6.1_quyche60_v2.json` (v2) |
| E6.2 | RAG trên kho quy chế (đánh giá tay) | TV3 | T3 | `rag/rag_quyche.yaml` | chưa | % đúng, % ảo giác | | `rag/E6.2.json` |
| E6.3 | Ablation cách chia chunk quy chế (tùy chọn) | TV2 | T3 | `retrieval/*.yaml` + `--set` | xong | Xong BM25 3 cách chia; theo Điều, mẫu số 51 HasAns | | `retrieval/E6.3.json` |

## TV2 tuần 2 — kết quả cuối 26/11/2026

Đã nhập đủ 15 JSON: E2.4–E2.8 trên val/test, ba trial alpha 0,3/0,5/0,7 trên val và BM25/dense quy chế. Toàn bộ metric tái tính từ run khớp JSON; kiểm tra CRC ZIP, qid/rank/PID/score và bốn FAISS index. Bằng chứng và hash ZIP: `retrieval/week2_import_validation.json`. JSON kết quả ghi import_provenance, hash JSON gốc và thống kê HasAns đã sửa; index/run nằm trong outputs/ được Git ignore.

Dense được chọn trên val là BGE-M3 (E2.5): R@10 val 89,44% so với e5-base 89,38% và vi-bi-encoder 77,34%. e5-base có test R@10 cao hơn BGE-M3, nhưng lựa chọn giữ theo val. Không dùng test để đổi encoder.

Hybrid weighted alpha=0,5 được chọn trên val (R@10=96,22%, MRR@10=84,89%). Test: R@1=74,28%, R@10=94,55%, MRR@10=81,61%, nDCG@10=84,78%; p50/p95=35,45/46,18 ms. RRF test R@10=93,21%, MRR@10=78,08%. File `week2_selection.json` giữ quyết định chọn; `configs/retrieval/{dense_best,hybrid_best,hybrid_rrf_selected}.yaml` tái lập cấu hình đã chạy.

Kho quy chế: 51 Điều/145 chunk, đã có BM25 và dense index. Trên 25 câu smoke (18 HasAns/7 NoAns), BM25/dense đều R@10=72% toàn bộ tập (100% trên 18 câu có gold); R@1 lần lượt 52%/64%, MRR@10 59,90%/68,00%. Đây là snapshot smoke25-v1; bản hiện hành ngày 27/11/2026 đã có 60 câu và audit nguồn. E6.1 đầy đủ vẫn là thí nghiệm tuần 3.

`tables/retrieval.csv` được sinh từ JSON có thật; không sửa bảng v1 đã đóng băng. Phần code và ma trận retrieval tuần 2 đã xong. Bộ câu hỏi quy chế đã hoàn tất ngày 27/11/2026. Quy trình CI/PR/merge tiếp tục theo cách làm việc của nhóm.

### Hoàn tất bộ quy chế 27/11/2026

Đã đối chiếu và bổ sung đủ 60 câu: 51 có đáp án, 9 NoAns; không trùng qid/nội dung, mọi tham chiếu ánh xạ được tới corpus. Audit nguồn có tại data/quyche_qa_source_audit.json; phần soạn/đối chiếu dùng AI hỗ trợ, không khai là review người. Các QC-smoke 25 câu giữ nguyên và có snapshot riêng.

QC-BM25-60_test.json là lượt kiểm tra CPU trên bộ hiện hành: R@1=68,33%, R@10=85,00% trên toàn bộ 60 câu (51/51 câu có gold tìm được top-10), MRR@10=74,52%. Không đổi siêu tham số, không dùng test để chọn cấu hình. Dense/hybrid 60 câu đã được bổ sung ở E6.1 tuần 3 bên dưới. Công việc dữ liệu tuần 2 TV2 đã hoàn tất.

## TV2 tuần 3 — 27/11/2026

E2.9: 24 trial trên val; chọn stopword=True, k1=0,9, b=0,75, R@10=92,96%, MRR@10=81,25%. Baseline 1,5/0,75/không stopword tái lập đúng E2.2 (R@10=92,53%). Stopword trước đây chưa lọc; nay có 20 từ chức năng cố định, không lấy từ test.

E2.10: 21 trial từ run cache val; chọn RRF-k=10, N=100, R@10=96,37%, MRR@10=82,07%. Weighted alpha0,5/N100 có MRR cao hơn (84,89%) nhưng R@10=96,22%; lựa chọn theo tiêu chí R@10 đã quy định, không kết luận ưu thế mọi metric. Không chạy test cấu hình mới. Config *_week3_selected không thay số v1/v2 đã đóng băng.

Curve test 3.814 câu của baseline tuần 2 ở figures/recall_at_k.pdf/png và tables/recall_at_k.csv. 50 lỗi trong 208 miss được lấy seed42 và đối chiếu nguồn; CSV công khai không có câu hỏi/ngữ cảnh ViQuAD thật, bản chi tiết nằm ở outputs/ bị ignore. Mẫu 50: 23 câu mơ hồ/tiền đề lệch, 16 thực thể/số liệu, 8 diễn đạt, 3 nguồn gần tương đương. Không ép nhãn tách từ khi chưa có bằng chứng. Không dùng tỷ lệ mẫu để ước lượng toàn bộ tập. Trong 208 miss, 107 là NoAns, 101 HasAns.

E6.1 complete: BM25/BGE-M3/hybrid weighted alpha=0,5 theo Điều duy nhất trên 51 HasAns có R@1=82,35/92,16/94,12%, MRR@10=89,62/94,61/96,41%, nDCG@10=91,68/95,76/96,80%; R@10 đều 100%. Bộ có tổng 60 câu, 9 NoAns được tách khỏi mẫu số retrieval. Các QC-*_60_test JSON chấm passage trên cả 60 câu nên có mẫu số khác (R@10=85%). Đã tính lại metric từ cả ba run, đối chiếu hash nguồn/code và kiểm tra index; xem week3_import_validation.json. Độ trễ được đo trên môi trường Kaggle: p50/p95 BM25 0,92/1,33 ms, BGE 19,68/22,70 ms, hybrid 21,39/23,59 ms; encoder chạy cuda:0, không ngoại suy sang máy khác. Bản đầy đủ của lần chạy này được giữ ở `E6.1_quyche60_v2.json`.

E6.1 v3 (29/11, 85 câu = 60 câu v2 + 25 câu TV1 `qc_q061`–`qc_q085`, audit `quyche85-v3`): `E6.1.json` đã ở trạng thái `complete` sau lượt GPU ngày 03/12 và kiểm chứng độc lập từ run. BM25 theo Điều trên 72 HasAns có R@1=87,50%, R@5=98,61%, R@10=100%, MRR@10=92,65%, nDCG@10=94,11% (chạy CPU). Tách theo nhóm: 51 câu cũ giữ đúng R@1=82,35% như v2 (tái lập được), còn 21 câu TV1 đạt R@1=R@10=MRR@10=100%. Như vậy câu TV1 trùng từ vựng với văn bản nhiều hơn, dễ với BM25; mức tăng của bộ 85 câu đến từ độ khó của câu hỏi, không phải retriever tốt hơn. Báo cáo nên tách số theo nhóm câu hoặc diễn đạt lại câu TV1. Dense BGE-M3/hybrid đã chạy GPU: R@1=91,67/95,83%, MRR@10=94,38/97,45%, R@10 đều 100% trên 72 HasAns. Xem quyche85_import_validation.json; không cần chạy lại GPU để đóng TV2.

E6.3 đã có BM25 theo Điều (51 chunk), Khoản (183), window200 (186). R@1 lần lượt 82,35/82,35/84,31%; R@10 đều 100% trên 51 HasAns. Cấu hình cố định, không chọn trên test, không suy ra hiệu quả dense từ thí nghiệm BM25 này. E2.11 tùy chọn chưa chạy.

## Tái lập TV2 tuần 4 — 03/12/2026

Chạy scripts/report/make_tables.py và make_figures.py từ clone chỉ có code/results, không cần raw/processed/outputs/model. Bảng mọi module và ledger ở results/tables, PNG/PDF ở results/figures, bản LaTeX/hình cho ACL ở reports/shared. Manifest sources.json ghi hash từng nguồn, trạng thái partial và thí nghiệm chưa chạy; không bịa số E4.x hoặc E2.11. E6.3.json hiện chấm 85 câu/72 HasAns; snapshot 60 câu/51 HasAns giữ riêng E6.3_quyche60_v2.json. E6.1 v3 đã complete trên 85 câu/72 HasAns: BM25/BGE/hybrid R@1=87,50/91,67/95,83%, MRR@10=92,65/94,38/97,45%, R@10 đều 100%. Đã tính lại metric và kiểm tra source/code/protocol/index: quyche85_import_validation.json. Snapshot aggregate v2 giữ ở E6.1_quyche60_v2.json; raw v2 ở archive/quyche60_v2/. Tên QC-*-60 giữ theo config lịch sử, n_examples trong file mới là 85; không hiểu hậu tố 60 là số câu hiện hành.
