# scripts/: điểm chạy dòng lệnh (CLI)

Mỗi script chỉ là một lớp **mỏng**: đọc `--config` (cộng `--set` nếu cần ghi đè), gọi hàm trong `src/viqa`, ghi file lớn vào `outputs/` và metric nhỏ vào `results/`. Không viết logic xử lý trong script.

| Thư mục | Script dự kiến | Người | Tuần |
|---|---|---|---|
| `data/` | `download_viquad.py`, `prepare_viquad.py` (TV1); `build_corpus.py`, `prepare_quyche.py` (TV2) | TV1, TV2 | T1–T2 |
| `qa/` | `train_qa.py`, `eval_qa.py`, `predict_qa.py` | TV1 | T1–T2 |
| `retrieval/` | `build_index.py`, `search.py`, `eval_retrieval.py` | TV2 | T1–T2 |
| `rag/` | `run_rag.py`, `eval_rag.py`, `sample_for_annotation.py` | TV3 | T2–T3 |
| `lora/` | `build_sft_data.py`, `train_lora.py` | TV1 | T2–T3 |
| `eval/` | `eval_hallucination.py` (TV3), `error_analysis.py` (TV1, TV2) | TV3, TV1 | T3 |
| `report/` | `make_tables.py`, `make_figures.py` | TV2 | T4 |

Mẫu lệnh: `python scripts/<nhóm>/<script>.py --config configs/<nhóm>/<file>.yaml [--set khóa=giá_trị ...]`

Mọi script khi chạy đều phải:
1. In ra config đã resolve, `exp_id` và git commit hash.
2. Ghi file kết quả theo đúng định dạng trong [docs/04](../docs/04-thi-nghiem-va-danh-gia.md).
3. Thoát với mã lỗi khác 0 nếu dữ liệu đầu vào sai schema.

Tham số chi tiết của từng script nằm trong [docs/modules/](../docs/modules/README.md).
