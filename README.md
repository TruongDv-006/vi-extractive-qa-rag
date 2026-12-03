# ViQA-RAG: hỏi đáp tiếng Việt bằng Extractive QA và RAG

Bài tập lớn môn **Học sâu**, **Đề tài 10**, Nhóm **XX**.

Repo xây dựng hai hệ thống hỏi đáp tiếng Việt:

1. **Extractive QA**: fine-tune XLM-R và PhoBERT trên UIT-ViQuAD 2.0 để trích câu trả lời từ đoạn văn cho sẵn. Đánh giá bằng EM và F1, tách riêng câu có đáp án (HasAns) và câu không có đáp án (NoAns).
2. **RAG (Retrieval-Augmented Generation)**: truy hồi bằng BM25 (nhóm tự cài), dense embedding hoặc hybrid trên kho tài liệu (các đoạn văn ViQuAD 2.0 và quy chế đào tạo), sau đó một LLM mã nguồn mở sinh câu trả lời **kèm nguồn**. Đánh giá bằng Recall@k, MRR, EM/F1 và tỉ lệ ảo giác.

Phần mở rộng: so sánh BM25, dense và hybrid · đánh giá ảo giác · QLoRA cho LLM nhỏ · chatbot demo.

## Thành viên

| | Họ tên | MSSV | GitHub | Vai trò chính |
|---|---|---|---|---|
| TV1 | Trường | | | Extractive QA và fine-tuning (QA, LoRA) |
| TV2 | Hưng | | | Retrieval và hạ tầng (BM25, dense, hybrid, kho tài liệu) |
| TV3 | Hoan | 24022334 | Hoan1710 | LLM, RAG và demo (prompt, pipeline, ảo giác, Gradio) |

Phân công chi tiết theo tuần xem ở [docs/01-ke-hoach-4-tuan.md](docs/01-ke-hoach-4-tuan.md).

## Trạng thái

- [x] **Tuần 0**: khung thư mục và tài liệu (`CLAUDE.md`, `docs/`)
- [ ] **Tuần 1**: môi trường, dữ liệu và split, baseline đầu tiên (XLM-R smoke, BM25, LLM closed-book), nộp **proposal**
- [ ] **Tuần 2**: QA với XLM-R và PhoBERT; retrieval BM25, dense, hybrid; RAG end-to-end; demo v0
- [ ] **Tuần 3**: LoRA, đánh giá ảo giác, ablation, nộp **milestone**
- [ ] **Tuần 4**: báo cáo cuối, slide, demo bản cuối, kiểm tra tái lập
- [ ] Tuần 5–6 (dự phòng): chỉnh bản nháp, nộp bản cuối, thuyết trình, vấn đáp

## Cấu trúc repo

```
configs/     YAML cho từng thí nghiệm (mỗi file có exp_id)
data/        raw/ interim/ processed/ (không commit) · samples/ manual/ (file nhỏ, có commit)
src/viqa/    package Python: common, text, data, qa, retrieval, generation, rag, lora, evaluation
scripts/     CLI mỏng gọi src/viqa
notebooks/   EDA, phân tích, runner Kaggle/Colab
tests/       pytest (chạy được trên CPU với dữ liệu mẫu)
app/         chatbot demo Gradio
results/     kết quả nhỏ (metric, bảng, hình, nhãn tay) và sổ đăng ký thí nghiệm
reports/     báo cáo LaTeX theo template ACL: proposal, milestone, final
slides/      slide thuyết trình và video demo
docs/        kế hoạch, cấu trúc, schema, đặc tả module, hướng dẫn báo cáo và vấn đáp
```

Mô tả chi tiết từng thư mục và file: [docs/02-cau-truc-thu-muc.md](docs/02-cau-truc-thu-muc.md).

## Tài liệu

Bắt đầu từ [docs/README.md](docs/README.md). Một số file quan trọng:

- [docs/00-tong-quan-de-tai.md](docs/00-tong-quan-de-tai.md): đề bài, checklist yêu cầu, tiêu chí chấm
- [docs/01-ke-hoach-4-tuan.md](docs/01-ke-hoach-4-tuan.md): kế hoạch và phân công theo ngày
- [docs/03-luong-du-lieu-va-giao-dien.md](docs/03-luong-du-lieu-va-giao-dien.md): schema dữ liệu và giao diện giữa các module
- [docs/04-thi-nghiem-va-danh-gia.md](docs/04-thi-nghiem-va-danh-gia.md): ma trận thí nghiệm và metric
- [CLAUDE.md](CLAUDE.md): quy ước chung (dành cho cả nhóm và Claude Code)

## Bắt đầu nhanh

Hướng dẫn có lệnh cụ thể cho Windows, CPU/GPU, checkpoint/index và nguồn số liệu: [Tái lập TV2 tuần 4](docs/tv2-reproducibility.md).

1. **Cài đặt**: `pip install -r requirements.txt && pip install -e .` (Python ≥ 3.10)
2. **Tải và chuẩn bị dữ liệu**: xem [data/README.md](data/README.md)
3. **Huấn luyện và đánh giá**: `python scripts/<nhóm>/<script>.py --config configs/<nhóm>/<file>.yaml`
4. **Tái tạo bảng và hình từ kết quả đã lưu (CPU, không cần tải dữ liệu/mô hình)**: `python -X utf8 scripts/report/make_tables.py` rồi `python -X utf8 scripts/report/make_figures.py` (hoặc `make report`).
5. **Chạy demo**: `python app/app.py --config configs/demo/demo.yaml`

## Dữ liệu, mô hình và giấy phép

- **UIT-ViQuAD 2.0** (UIT NLP Group): dùng theo giấy phép của nhóm tác giả, **không đưa vào repo**. Xem [data/README.md](data/README.md).
- **Quy chế đào tạo**: văn bản công khai của trường, nguồn được ghi trong [data/README.md](data/README.md).
- Dữ liệu lớn, checkpoint và index không đưa vào repo. Link tải ngoài được ghi trong [results/README.md](results/README.md).
- Mô hình pretrained và thư viện bên ngoài đều được trích dẫn trong báo cáo, kèm ghi rõ phần nào nhóm tự cài đặt. Xem [docs/08-tai-lieu-tham-khao.md](docs/08-tai-lieu-tham-khao.md).

## Khai báo sử dụng AI

Việc sử dụng công cụ AI được khai báo trong báo cáo cuối (mục "Khai báo sử dụng công cụ AI"), theo quy định của môn học.

## TV2 — kết quả tuần 2

Đã có kết quả E2.4–E2.8 val/test, toàn bộ index và smoke BM25/dense quy chế. Dense chọn theo val: BGE-M3; hybrid tốt nhất theo val: weighted alpha=0,5. Config tích hợp: `configs/retrieval/dense_best.yaml`, `configs/retrieval/hybrid_best.yaml`. Test hybrid R@10=94,55%, MRR@10=81,61%.

Xem `docs/tv2-week2-status.md` và `results/README.md` để lấy số liệu, lệnh tái lập và hướng dẫn tái lập. Ngày 27/11/2026 đã hoàn tất bộ quy chế 60 câu (51 HasAns/9 NoAns), có audit nguồn và snapshot bộ smoke 25 câu cũ.

## TV2 — tuần 3

Chạy phần CPU: `python scripts/retrieval/run_week3.py` (E2.9/E2.10 chỉ val, curve/error từ test đã chốt). `python scripts/retrieval/eval_quyche.py --chunking` chạy E6.3; `--systems bm25` chạy phần BM25 của E6.1. Đã nhập và kiểm chứng kết quả GPU E6.1 đủ ba hệ thống trên 145 đoạn/60 câu; hybrid đạt R@1=94,12%, R@10=100%, MRR@10=96,41% theo Điều trên 51 HasAns. Các đầu việc chính tuần 3 TV2 đã hoàn tất trên snapshot 60 câu. Nhóm đã bổ sung bộ v3 85 câu: E6.1 v3 đã đủ ba hệ thống và được kiểm chứng từ ZIP GPU; hybrid R@1=95,83%, R@10=100%, MRR@10=97,45% trên 72 HasAns (13 NoAns tách riêng). E6.3 cũng đã có; không dùng số 60 câu thay cho 85 câu. E2.11 là tùy chọn chưa chạy. Trạng thái chi tiết và hướng dẫn tự commit: docs/tv2-week3-status.md. Không có commit tự động trong các CLI.

## TV2 — tuần 4

Đã có bộ sinh CSV/LaTeX cho QA, retrieval, RAG, LoRA và ledger metric có hash nguồn; bộ sinh hình từ kết quả đã commit; nội dung retrieval và Limitations cho báo cáo cuối. Xem [trạng thái](docs/tv2-week4-status.md) và [hướng dẫn tái lập](docs/tv2-reproducibility.md). Bản báo cáo chung vẫn cần TV1/TV3 ghép nội dung, tập thuyết trình và mock vấn đáp.
