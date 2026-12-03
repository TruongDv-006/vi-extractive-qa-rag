# Tái lập phần TV2 — 03/12/2026

Chạy từ gốc repo `viqa-rag`. Các số lấy từ JSON/CSV đã lưu; không dùng notebook để chứa logic chính. Không cần GPU để sinh lại sản phẩm báo cáo.

## 1. Môi trường

Python 3.10 hoặc 3.11. Trên Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
python -m pip install --upgrade pip
# CPU: đủ chạy kiểm thử, BM25, bảng/hình; torch cài riêng theo máy.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . pytest ruff matplotlib pyvi faiss-cpu sentence-transformers "transformers>=4.46,<5" pymupdf python-docx bm25s
```

Trên Kaggle dùng PyTorch/CUDA có sẵn, không cài đè torch CPU. Cài `requirements.txt` cho huấn luyện/sinh; bitsandbytes/QLoRA nên chạy Linux GPU theo notebook. Phiên bản cài của lượt chạy cũ nằm trong notebook/log kết quả; khoảng phiên bản trong requirements không phải lockfile tuyệt đối. Không đặt HF token trong repo. `PYTHONUTF8=1` truyền cả cho subprocess Windows, tránh lỗi in tiếng Việt.

## 2. Tái tạo bảng và hình từ một clone sạch

```powershell
python -X utf8 scripts/report/make_tables.py
python -X utf8 scripts/report/make_figures.py
python -m pytest -q
make lint
# Có GNU Make: make report (tương đương hai lệnh report trên).
```

Không cần `data/raw`, `data/processed`, `outputs` hay HF token cho hai CLI report. CSV ở `results/tables/{qa,retrieval,rag,lora,regulation,metrics}.csv`; bảng module chỉ xuất nếu module có metric. Ledger `metrics.csv` giữ `source`, `status`, `view`, `metric`, `value`; `sources.json` giữ SHA-256 và kết quả còn thiếu. LaTeX ở `reports/shared/tables/`, hình PNG/PDF ở `results/figures/` và `reports/shared/figures/`.

Các file cùng exp_id nhưng khác phiên bản được giữ riêng theo `source`. Không cộng số 60 câu và 85 câu, không đưa metric passage toàn bộ câu vào metric Điều answerable-only. `E6.1.json` v3 đã complete trên 85 câu/72 HasAns sau khi kiểm chứng ZIP GPU; snapshot hoàn chỉnh v2 ở `E6.1_quyche60_v2.json`. E6.3 giữ snapshot v2 và có lượt mới v3. E2.9/E2.10 là kết quả chọn trên val, chưa phải test của cấu hình mới. Bảng chính retrieval chỉ dùng test tuần 2 cố định. E4.1/E4.2 chưa có thì không sinh hình ảo giác hoặc tự gộp nhãn thay TV3.

## 3. Dữ liệu và tiền xử lý

ViQuAD theo giấy phép tác giả, không phát hành lại ngữ cảnh trong repo. Xem `data/README.md` để tải đúng revision và kiểm tra số lượng:

```powershell
python scripts/data/download_viquad.py
python scripts/data/prepare_viquad.py
python scripts/data/build_corpus.py --config configs/base.yaml
python scripts/data/prepare_quyche.py --config configs/base.yaml
```

ViQuAD train/val/test: 24.932/3.522/3.814 câu; kho gộp 4.658 đoạn. Quy chế cần PDF có lớp chữ đúng tên trong `configs/base.yaml` đặt vào `data/raw/quyche/`; kết quả 145 chunk, 85 qrels v3 (72 HasAns/13 NoAns). SHA và audit ở `results/data/`. Bộ 60 câu cũ là snapshot để tái lập lịch sử, không phải bộ hiện hành.

## 4. Retrieval và GPU

```powershell
# BM25 và đánh giá trên val/test
python scripts/retrieval/build_index.py --config configs/retrieval/bm25_word.yaml
python scripts/retrieval/eval_retrieval.py --config configs/retrieval/bm25_word.yaml --split val
python scripts/retrieval/eval_retrieval.py --config configs/retrieval/bm25_word.yaml --split test
# Ma trận dense/hybrid tuần 2: GPU, có corpus/qrels ViQuAD
python scripts/retrieval/run_week2.py
# Ablation/curve/error từ các run đã có; không gọi lại encoder
python scripts/retrieval/run_week3.py
# Quy chế hiện hành
python scripts/retrieval/eval_quyche.py --systems bm25
python scripts/retrieval/eval_quyche.py --chunking
# Chỉ trên GPU, hoàn tất E6.1 v3 (có thể dùng lại index corpus 145 đoạn nếu hash khớp)
python scripts/retrieval/eval_quyche.py --build-dense
```

Notebook `notebooks/colab/run_retrieval_week2.ipynb` cho ViQuAD; `run_retrieval_quyche85.ipynb` cho bộ quy chế mới. Bundle 85 câu do assistant bàn giao chỉ chứa quy chế và code cần chạy, kèm hash; không cần tải lại ViQuAD. Gói có index BGE 145 đoạn đã kiểm chứng, nên chỉ cần encode truy vấn. Lượt v3 đã chạy và nhập đủ ba hệ thống; biên bản ở results/retrieval/quyche85_import_validation.json. Khi chạy lại, tải ZIP kết quả rồi đối chiếu nguồn/protocol và tính lại metric trước khi nhập. Batch 4 tự hạ 2/1 khi OOM; checkpoint cho phép chạy tiếp. Đừng dùng ZIP 60 câu để khôi phục kết quả 85 câu.

Alias tích hợp RAG: `configs/retrieval/dense_best.yaml` (BGE-M3), `hybrid_best.yaml` (weighted alpha 0,5 từ val). Alias `*_week3_selected` chỉ chứa lựa chọn ablation trên val; không ghép hai optimum rồi khai là đã đo. E3.8 dùng cấu hình lịch sử riêng (RRF + e5 + reader), không đổi theo alias mới.

## 5. QA, LoRA, RAG và demo

```powershell
# Huấn luyện/đánh giá cần GPU và dữ liệu đã chuẩn bị.
python scripts/qa/train_qa.py --config configs/qa/xlmr_large.yaml
python scripts/qa/eval_qa.py --config configs/qa/xlmr_large.yaml --split test
python scripts/lora/train_lora.py --config configs/lora/qwen2.5-1.5b_qlora.yaml
python scripts/rag/run_rag.py --config configs/rag/rag_hybrid.yaml
python scripts/rag/eval_rag.py --config configs/rag/rag_hybrid.yaml --set eval.split=test
python app/app.py --config configs/demo/demo.yaml
```

Runner và tham số riêng: `notebooks/colab/run_qa.ipynb`, `run_lora.ipynb`, `run_demo.ipynb`. Đừng gọi lại train để chỉ sinh bảng báo cáo. Demo cần index đã dựng và model/adapter đúng config, không phải chỉ một clone code. Trên máy CPU ưu tiên BM25 + reader, không nạp 7B 4-bit; checkpoint reader vẫn cần đủ RAM.

Checkpoint XLM-R-large: https://huggingface.co/truongdinh/viqa-xlmr-large-E1.3 ; adapter: https://huggingface.co/truongdinh/viqa-qwen2.5-1.5b-qlora-E5.1 . Các repo này private, cần được TV1 cấp quyền; tải cả `null_threshold.json` của reader, không tune lại threshold trên test. Model gốc tải theo tên trong config. Link HF/W&B từng thí nghiệm đã ghi trong `results/README.md`.

Index TV2 hiện có local ở `outputs/retrieval/`, không có URL phát hành công khai được xác minh. Các gói Kaggle bàn giao chứa index quy chế; các index ViQuAD tái dựng bằng config/run_week2. Không tạo link Drive/HF giả hoặc đưa ngữ cảnh ViQuAD vào repo để thay thế bước tải dữ liệu.

## 6. Thống kê và giới hạn tái lập

`viqa.evaluation.stats.bootstrap_ci(scores, n, seed)` trả percentile CI 95% của trung bình; `paired_bootstrap(a,b,n,seed)` trả p-value hai phía dưới giả thuyết chênh lệch trung bình bằng 0, lấy mẫu theo cặp và tâm hóa. Caller phải căn đúng qid trước; không đưa hai mảng tổng hợp hoặc F1 gộp vào API điểm theo câu. Seed mặc định 42; giữ nguyên đơn vị input. Không tự gắn CI cho số tổng khi chưa có điểm theo từng ví dụ. Không suy ra biến thiên giữa seed huấn luyện từ CI theo câu hỏi.

Nguồn chính báo cáo: JSON đã commit, manifest hash của bảng/hình và các snapshot phiên bản. PDF final vẫn do TV1 ghép/biên tập từ `reports/final/`; TV2 cung cấp retrieval, đoạn Related Work và Limitations. `latexmk main.tex` trong `reports/final` dùng XeLaTeX và ACL ở `reports/shared`. Chưa gọi một bản nháp có TODO là báo cáo cuối đã nộp.
