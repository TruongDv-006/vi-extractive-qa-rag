# TV2 tuần 3 — trạng thái 27/11/2026

## Cập nhật 03/12/2026 — bộ quy chế v3

Các phần hoàn tất bên dưới là snapshot v2 (60 câu). Nhóm bổ sung bộ v3 85 câu (72 HasAns/13 NoAns): E6.1 BM25 và E6.3 đã chạy lại, snapshot E6.3 v2 giữ ở E6.3_quyche60_v2.json. E6.1 v3 đã complete sau khi nhập ZIP GPU: BM25/BGE/hybrid R@1=87,50/91,67/95,83%, MRR@10=92,65/94,38/97,45%, R@10 đều 100% trên 72 HasAns. Đã đối chiếu nguồn/code/protocol và tính lại metric từ run; xem results/retrieval/quyche85_import_validation.json. Các đầu việc chính TV2 tuần 3 hoàn tất cả bộ hiện hành. Các đầu việc E2.9/E2.10/curve/50 lỗi vẫn hoàn tất. Xem docs/tv2-week4-status.md và docs/tv2-reproducibility.md.

Theo yêu cầu người dùng: chỉ sửa working tree và cung cấp lệnh để thành viên tự commit; không tự commit/push. Hai commit tuần 2 đã có từ trước không bị sửa.

## Phần đã chạy thực

- T3-TV2-01: xong E2.9 (24 BM25 grid trên val) và E2.10 (21 fusion replay trên val). Chọn R@10 rồi MRR@10; không chạy test cấu hình mới. Baseline E2.2 khớp hoàn toàn. Stopword=True đã được sửa thành lọc thật 20 từ cố định.
- Đã có đường cong Recall@k, k=1..100, trên test 3.814 câu với cấu hình tuần 2 cố định; CSV/PDF/PNG nằm trong results/tables và results/figures.
- T3-TV2-02: xong 50 mẫu reservoir seed42 trong 208 miss top-10; có nhãn/lý do đối chiếu nguồn bằng AI, notebook phân tích. 28 mẫu NoAns, 22 HasAns. Không gọi đây là nhãn người độc lập. Ngữ cảnh ViQuAD thật ở outputs/, không đưa vào bảng có commit.
- T3-TV2-03: E6.1 complete, đủ BM25/BGE-M3/hybrid weighted alpha=0,5. Theo Điều duy nhất trên 51 HasAns, R@1 lần lượt 82,35/92,16/94,12%; MRR@10 89,62/94,61/96,41%; R@10 đều 100%. Loại riêng 9 NoAns khỏi mẫu số retrieval.
- E6.3 tùy chọn đã chạy BM25 với ba cách chia chunk (Điều/Khoản/window200); số liệu trong E6.3.json. Không chọn cấu hình trên test.
- Đã có nội dung kỹ thuật cho milestone: reports/milestone/section_retrieval_week3_draft.tex.

## Kết quả cuối đã kiểm chứng

Đã nhập TV2_week3_results.zip ngày 27/11/2026. Tính lại toàn bộ metric passage/Điều từ ba run đều khớp; hash corpus, qrels và implementation khớp repo. Index BGE-M3 có đủ 145 PID, vector 1024 chiều hữu hạn và chuẩn hóa L2. Biên bản ở results/retrieval/week3_import_validation.json.

Các đầu việc chính T3-TV2-01/02/03 đã hoàn tất. E2.11 reranker là TC (tùy chọn), chưa chạy và không thuộc phần hoàn tất này. Nhãn phân tích lỗi có AI hỗ trợ, không khai là đánh giá người độc lập. Không cần chạy lại GPU cho E6.1.

Kiểm tra cuối: pytest 201 passed; Ruff theo phạm vi CI đạt; bảng retrieval sinh lại đủ 26 dòng; git diff --check đạt. Không stage/commit/push.

## Lệnh tái lập

```powershell
python scripts/retrieval/run_week3.py
python scripts/retrieval/eval_quyche.py --systems bm25
python scripts/retrieval/eval_quyche.py --chunking
# Trên GPU sau khi chuẩn bị corpus/qrels:
python scripts/retrieval/eval_quyche.py --build-dense
```

Các alias *_week3_selected chỉ ghi lựa chọn val của từng sweep. Fusion sweep vẫn dùng BM25 gốc E2.2, không ghép thêm BM25 stopword mới rồi khai là đã đo. Các config tuần 2 giữ nguyên.

## Hướng dẫn tự commit

Đọc `git diff` và `git status` trước. Giữ Lab08_Dot_Product.ipynb ngoài các commit TV2. Không stage raw/processed/outputs, ZIP, model hoặc ngữ cảnh ViQuAD thật.

```powershell
git add -- src/viqa/retrieval/ablation.py src/viqa/retrieval/week3.py src/viqa/retrieval/quyche_experiments.py src/viqa/text/stopwords.py src/viqa/text/tokenize.py src/viqa/evaluation/retrieval_analysis.py scripts/retrieval/run_week3.py scripts/retrieval/eval_quyche.py tests/test_retrieval_ablation.py configs/retrieval/week3.yaml configs/retrieval/bm25_week3_selected.yaml configs/retrieval/hybrid_week3_selected.yaml configs/retrieval/quyche_bge_m3_60.yaml configs/retrieval/quyche_hybrid_60.yaml .github/workflows/ci.yml Makefile
git commit -m "feat(retrieval): add week-three ablation and article evaluation"

git add -- results/retrieval/E2.9.json results/retrieval/E2.10.json results/retrieval/E6.1.json results/retrieval/QC-BM25-60_test.json results/retrieval/QC-BGE-60_test.json results/retrieval/QC-HYBRID-60_test.json results/retrieval/week3_import_validation.json results/retrieval/E6.3.json results/retrieval/error_analysis_50.csv results/retrieval/error_analysis_summary.json results/retrieval/recall_curves.json results/tables/recall_at_k.csv results/tables/retrieval.csv results/figures/recall_at_k.pdf results/figures/recall_at_k.png data/manual/retrieval_error_labels_v1.json
git commit -m "exp(retrieval): record verified week-three experiments and error analysis"

git add -- README.md CLAUDE.md docs/02-cau-truc-thu-muc.md docs/07-on-tap-van-dap.md docs/modules/04-retrieval.md docs/modules/07-danh-gia-va-ket-qua.md docs/tv2-week3-status.md results/README.md notebooks/README.md notebooks/analysis/20_tv2_retrieval-analysis.ipynb notebooks/colab/run_retrieval_week3.ipynb reports/milestone/section_retrieval_week3_draft.tex
git commit -m "docs(tv2): document completed week-three findings"
```

Đây là hướng dẫn để người dùng tự chạy, assistant không thực thi các lệnh commit trên.
