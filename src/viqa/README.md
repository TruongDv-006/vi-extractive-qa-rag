# src/viqa/: package Python chính

Toàn bộ logic của dự án nằm trong package này. Package được cài bằng `pip install -e .` sau khi có `pyproject.toml` (task T1-TV2-01). `scripts/`, `app/` và `notebooks/` chỉ **gọi** hàm của package, không tự chứa logic.

| Subpackage | Chức năng | Người | Tuần | Đặc tả |
|---|---|---|---|---|
| `common/` | Config YAML, đọc/ghi JSONL, đường dẫn, seed, W&B, đo thời gian | TV2 | T1 | [modules/01](../../docs/modules/01-ha-tang-va-tien-ich.md) |
| `text/` | Chuẩn hóa Unicode và dấu thanh, tách từ, tokenizer cho BM25 | TV2 | T1 | [modules/02](../../docs/modules/02-du-lieu-va-xu-ly-tieng-viet.md) |
| `data/` | Đọc ViQuAD và chia split; dựng kho đoạn văn và qrels; xử lý quy chế; chia chunk | TV1 (viquad), TV2 (corpus, quyche, chunking) | T1–T2 | [modules/02](../../docs/modules/02-du-lieu-va-xu-ly-tieng-viet.md) |
| `qa/` | Extractive QA: tiền xử lý, căn chỉnh PhoBERT, span head, huấn luyện, hậu xử lý, predictor | TV1 | T1–T2 | [modules/03](../../docs/modules/03-extractive-qa.md) |
| `retrieval/` | BM25 tự cài, dense + FAISS, hybrid, reranker (tùy chọn) | TV2 | T1–T3 | [modules/04](../../docs/modules/04-retrieval.md) |
| `generation/` | Nạp LLM, prompt có version, tách câu trả lời, nguồn trích dẫn và câu từ chối | TV3 | T1–T2 | [modules/05](../../docs/modules/05-sinh-cau-tra-loi-va-rag.md) |
| `rag/` | Pipeline RAG (retriever → LLM) và pipeline retriever → extractive reader | TV3 (`reader_pipeline`: TV1) | T2 | [modules/05](../../docs/modules/05-sinh-cau-tra-loi-va-rag.md) |
| `lora/` | Dữ liệu SFT và huấn luyện QLoRA | TV1 | T2–T3 | [modules/06](../../docs/modules/06-lora.md) |
| `evaluation/` | Metric cho QA, retrieval, RAG; đánh giá ảo giác; phân tích lỗi; bootstrap CI | TV1, TV2, TV3 | T1–T3 | [modules/07](../../docs/modules/07-danh-gia-va-ket-qua.md) |

Quy ước: identifier viết tiếng Anh, docstring và comment viết tiếng Việt. Hàm public phải có type hints và có unit test trong `tests/`.
Hiện mỗi thư mục mới chỉ có `.gitkeep`. Các file `.py` (kể cả `__init__.py`) sẽ được tạo theo task trong [docs/01-ke-hoach-4-tuan.md](../../docs/01-ke-hoach-4-tuan.md).
