# TV2 tuần 2 — bàn giao ngày 26/11/2026

- T2-TV2-01–02: xong ba dense index 4.658 đoạn; E2.4–E2.6 có val/test và p50/p95 encode/search thực trên CUDA.
- T2-TV2-03: factory nạp BM25/dense/hybrid; đã có config dense_best và hybrid_best để TV3 dùng.
- T2-TV2-04: xong RRF k=60/top-100 và weighted min-max, thử alpha 0,3/0,5/0,7 trên val. Dense chọn BGE-M3; alpha chọn 0,5. E2.7–E2.8 đủ val/test.
- T2-TV2-05: xong parser/chunk, 51 Điều/145 chunk, BM25 và dense quy chế đã index.
- T2-TV2-06: validator và ánh xạ qrels đã chạy; hiện 25 câu đã soát bằng công cụ, chờ nhóm review nhãn và bổ sung đủ 60–90 câu.
- T2-TV2-07: Makefile/CI CPU đã có; local tests/lint đã chạy. GitHub CI sẽ chạy khi thành viên tự push.

## Kết quả và bằng chứng

Weighted hybrid test: Recall@1=74,28%, Recall@10=94,55%, MRR@10=81,61%, nDCG@10=84,78%, latency p50/p95=35,45/46,18 ms. Encoder/alpha đều được chọn theo val. Tất cả 15 JSON khớp khi tái tính từ run; bốn dense index đúng PID, kích thước và vector hữu hạn chuẩn hóa L2.

Nguồn: results/retrieval/*.json, week2_selection.json, week2_import_validation.json; CSV sinh lại bằng `python scripts/report/make_tables.py`. Run/index lớn ở outputs/retrieval, ZIP gốc local được ignore. Không sửa bản v1 đã đóng băng.

## Tích hợp tiếp

TV3 dùng configs/retrieval/dense_best.yaml cho RAG dense; configs/retrieval/hybrid_best.yaml cho RAG hybrid. Có thể truyền `--set retriever_config=<đường dẫn>` vào scripts/rag/run_rag.py. RRF đã chọn BGE-M3 có config hybrid_rrf_selected.yaml. Giữ config/thí nghiệm reader E3.8 cũ để tái lập số đã công bố.

Phần code và thí nghiệm retrieval TV2 đã hoàn tất. Còn nhóm duyệt nhãn/bổ sung câu hỏi quy chế và quy trình review/commit/merge. Không đánh dấu DoD cả nhóm tuần 2 hoàn tất thay cho TV1/TV3.
