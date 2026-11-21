# Đặc tả module

Mỗi file trong thư mục này mô tả **chi tiết đến từng file** của một nhóm module: vai trò, các thành phần chính (mô tả bằng lời, chưa phải code), đầu vào và đầu ra, phụ thuộc, tuần thực hiện, các khóa config, lệnh chạy, test, lưu ý kỹ thuật và Definition of Done.

| File | Phạm vi trong repo | Chủ module | Reviewer |
|---|---|---|---|
| [01-ha-tang-va-tien-ich.md](01-ha-tang-va-tien-ich.md) | `requirements.txt`, `pyproject.toml`, `.env.example`, `Makefile`, `.github/`, `configs/base.yaml`, `src/viqa/common/`, `tests/` (khung), `notebooks/colab/00_template_runner.ipynb` | TV2 | TV3 |
| [02-du-lieu-va-xu-ly-tieng-viet.md](02-du-lieu-va-xu-ly-tieng-viet.md) | `data/`, `src/viqa/text/`, `src/viqa/data/`, `scripts/data/`, `notebooks/eda/` | TV1 (ViQuAD), TV2 (text, corpus, quy chế) | TV2, TV3 |
| [03-extractive-qa.md](03-extractive-qa.md) | `src/viqa/qa/`, `configs/qa/`, `scripts/qa/` | TV1 | TV2 |
| [04-retrieval.md](04-retrieval.md) | `src/viqa/retrieval/`, `configs/retrieval/`, `scripts/retrieval/` | TV2 | TV3 |
| [05-sinh-cau-tra-loi-va-rag.md](05-sinh-cau-tra-loi-va-rag.md) | `src/viqa/generation/`, `src/viqa/rag/`, `configs/rag/`, `scripts/rag/` | TV3 (`reader_pipeline`: TV1) | TV1 |
| [06-lora.md](06-lora.md) | `src/viqa/lora/`, `configs/lora/`, `scripts/lora/` | TV1 | TV2 |
| [07-danh-gia-va-ket-qua.md](07-danh-gia-va-ket-qua.md) | `src/viqa/evaluation/`, `scripts/eval/`, `scripts/report/`, `results/`, `notebooks/analysis/` | TV1, TV2, TV3 (mỗi người một phần) | Luân phiên |
| [08-demo-chatbot.md](08-demo-chatbot.md) | `app/`, `configs/demo/`, `notebooks/colab/run_demo.ipynb` | TV3 | TV1 |

## Khung chung của một doc module

1. **Mục tiêu** và yêu cầu tương ứng trong đề.
2. **Người phụ trách, reviewer, tuần.**
3. **Cây file** của module.
4. **Đặc tả từng file:** vai trò, thành phần chính, vào → ra, phụ thuộc, tuần.
5. **Cấu hình:** các khóa YAML, ý nghĩa và giá trị mặc định.
6. **Lệnh chạy dự kiến.**
7. **Kiểm thử:** những gì cần test.
8. **Lưu ý kỹ thuật** và các lỗi dễ mắc.
9. **Definition of Done.**
10. **Câu hỏi vấn đáp liên quan**, trỏ về [07](../07-on-tap-van-dap.md).

Khi code thay đổi khác với đặc tả, **chủ module cập nhật doc ngay trong cùng PR**. Giao diện giữa các module (đầu vào, đầu ra) phải khớp với [03](../03-luong-du-lieu-va-giao-dien.md).
