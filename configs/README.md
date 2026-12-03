# configs/: cấu hình thí nghiệm (YAML)

Mọi siêu tham số, đường dẫn dữ liệu và tên mô hình đều đặt ở đây. **Không hard-code trong code.**
Đặc tả đầy đủ xem ở [docs/04-thi-nghiem-va-danh-gia.md](../docs/04-thi-nghiem-va-danh-gia.md) và các file trong [docs/modules/](../docs/modules/README.md).

## Quy ước

- Mỗi file YAML ứng với **một thí nghiệm** và có khóa `exp_id` trùng với ID trong ma trận thí nghiệm (vd. `E1.1`).
- Mọi file kế thừa `configs/base.yaml` (seed, đường dẫn, W&B project...) qua khóa `base:`. File con chỉ ghi phần khác với base.
- Khi chạy có thể ghi đè nhanh bằng `--set train.learning_rate=5e-5`. Nếu kết quả được đưa vào báo cáo thì bắt buộc phải có file config riêng, không chỉ dựa vào `--set`.
- Tên file viết chữ thường theo dạng `<mô_hình>_<biến_thể>.yaml`.

## File dự kiến

| Thư mục | File (dự kiến) | Người | Tuần |
|---|---|---|---|
| `./` | `base.yaml` | TV2 | T1 |
| `qa/` | `xlmr_base.yaml`, `xlmr_large.yaml`, `phobert_base.yaml`, `phobert_large.yaml` | TV1 | T1–T2 |
| `retrieval/` | `bm25_syllable.yaml`, `bm25_word.yaml`, `dense_me5_base.yaml`, `dense_bge_m3.yaml`, `dense_vi_biencoder.yaml`, `hybrid_rrf.yaml`, `hybrid_weighted.yaml`, `rerank_bge.yaml` (tùy chọn) | TV2 | T1–T3 |
| `rag/` | `closed_book.yaml`, `rag_bm25.yaml`, `rag_dense.yaml`, `rag_hybrid.yaml`, `rag_oracle.yaml`, `reader_hybrid.yaml`, `rag_hybrid_lora.yaml`, `rag_quyche.yaml` | TV3 (`reader_hybrid`: TV1) | T1–T3 |
| `lora/` | `qwen2.5-1.5b_qlora.yaml` | TV1 | T2–T3 |
| `hallucination/` | `E4.2_nli.yaml` (NLI, CPU), `E4.2_llm.yaml` (LLM-judge, Kaggle), `E4.3_refusal.yaml` (gộp metric từ chối) | TV3 | T3–T4 |
| `demo/` | `demo.yaml` | TV3 | T2 |

Ý nghĩa từng khóa của mỗi loại config được mô tả trong doc của module tương ứng (mục "Cấu hình").
