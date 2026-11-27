# notebooks/: EDA, phân tích, chạy trên Kaggle/Colab

**Không đặt logic chính trong notebook.** Notebook chỉ import từ `viqa` hoặc gọi `scripts/`. Giảng viên chấm script và khả năng tái lập, còn notebook thì khó review và khó kiểm tra trùng lặp.

| Thư mục | Nội dung | Ví dụ (dự kiến) |
|---|---|---|
| `eda/` | Khám phá dữ liệu, thống kê cho data card | `01_tv1_eda-viquad.ipynb`, `02_tv2_eda-quyche.ipynb` |
| `analysis/` | Phân tích lỗi và trực quan hóa cho báo cáo | `10_tv1_qa-error-analysis.ipynb`, `20_tv2_retrieval-analysis.ipynb`, `30_tv3_rag-hallucination.ipynb` |
| `colab/` | Notebook chạy trên GPU: clone repo → cài đặt → nạp secrets → chạy script → đẩy kết quả | `00_template_runner.ipynb` (TV2, T1), `run_qa.ipynb`, `run_retrieval.ipynb`, `run_rag.ipynb`, `run_lora.ipynb`, `run_demo.ipynb` |

## Quy ước

- Đặt tên theo dạng `NN_tvX_mo-ta.ipynb` (NN là số thứ tự, tvX là người tạo).
- Ô đầu tiên ghi mục đích, người chạy, ngày chạy và commit hash của repo đang dùng.
- Xóa output nặng (ảnh lớn, log dài) trước khi commit. Hình dùng cho báo cáo lưu vào `results/figures/`.
- Secrets (`HF_TOKEN`, `WANDB_API_KEY`) lấy từ Kaggle Secrets hoặc Colab Secrets, **tuyệt đối không ghi vào notebook**.
- Runner trên Kaggle/Colab phải checkout đúng branch/commit, chạy script với config trong `configs/`, rồi tải checkpoint lên HF Hub (private). Không chỉnh code trực tiếp trong notebook.

Hướng dẫn chạy trên Kaggle/Colab: [docs/04-thi-nghiem-va-danh-gia.md](../docs/04-thi-nghiem-va-danh-gia.md) (mục "Chạy trên Kaggle/Colab").

## Phân tích retrieval tuần 3

`analysis/20_tv2_retrieval-analysis.ipynb` đọc JSON/CSV/hình đã sinh từ CLI, không chạy model. Chỉ xem 8–10 dòng đầu để notebook nhẹ. Câu hỏi/ngữ cảnh thật chỉ đọc từ outputs/retrieval/week3/error_analysis_50_private.csv local; không lưu vào notebook có commit. Phần GPU E6.1 dùng notebook Kaggle nhỏ + bundle riêng, chỉ quy chế 145 đoạn/60 câu.
