# Module 06: Fine-tune LLM nhỏ bằng (Q)LoRA

## 1. Mục tiêu

Đáp ứng phần **mở rộng** của đề: *fine-tune LLM nhỏ bằng LoRA*. Nhóm kiểm tra xem QLoRA trên một LLM khoảng 1.5B, huấn luyện bằng dữ liệu tạo từ ViQuAD train, có:
1. trả lời **ngắn và đúng định dạng** hơn (gần với span, có trích `[i]`),
2. **từ chối đúng** hơn khi tài liệu không có thông tin (câu không có đáp án),
3. **ít ảo giác** hơn (đánh giá ở E4.1)

so với chính mô hình đó trước khi fine-tune, và so với LLM chính lớn hơn dùng zero-shot hoặc few-shot.

## 2. Phụ trách

- **Chủ module:** TV1 (chuyển từ gợi ý ban đầu của đề sang để cân tải T3, ghi rõ trong báo cáo) · **Reviewer:** TV2 · TV3 hỗ trợ phần đánh giá qua `run_rag`
- **Tuần:** T2 (dữ liệu SFT, task T2-TV1-07) → T3 (huấn luyện và đánh giá, T3-TV1-01, 02)

## 3. Cây file

```
src/viqa/lora/
├── __init__.py
├── data.py                 T2   ViQuAD train → hội thoại SFT (có đoạn nhiễu, xáo vị trí)
└── train.py                T3   QLoRA (peft + trl), chỉ tính loss trên phần trả lời
configs/lora/qwen2.5-1.5b_qlora.yaml     T2–T3
configs/rag/rag_hybrid_lora.yaml         T3   (đánh giá: generator.adapter)
scripts/lora/
├── build_sft_data.py       T2
└── train_lora.py           T3
notebooks/colab/run_lora.ipynb           T3
results/lora/E5.1.json, E5.2.json        T3
```

## 4. Dữ liệu SFT (`lora/data.py`)

1. **Nguồn:** chỉ lấy từ **split train**. Có test kiểm tra không lọt qid nào của val hoặc test.
2. **Mỗi mẫu** dùng **cùng template** `prompts.py` v1 để huấn luyện khớp với lúc suy luận:
   - Tài liệu gồm **đoạn đúng** và **2–4 đoạn nhiễu** lấy bằng BM25 trên kho (bỏ đoạn đúng ra), **xáo thứ tự** để đoạn đúng không luôn ở `[1]`.
   - Câu trả lời mẫu: với câu có đáp án là `"<đáp án> [i]"` (i là vị trí đoạn đúng); với câu không có đáp án là đúng câu `"Không tìm thấy thông tin trong tài liệu."`.
3. **Kích thước:** 5–10 nghìn mẫu cho train (lấy mẫu ngẫu nhiên, seed 42) và 500 mẫu cho val (lấy từ đầu ra val của script, chỉ dùng để theo dõi loss).
4. **Tỉ lệ câu không có đáp án:** giữ như dữ liệu gốc (E5.1); E5.2 thử 15% so với 30% (tùy chọn).
5. Ghi theo schema [03 §3.8](../03-luong-du-lieu-va-giao-dien.md#38-dữ-liệu-sft-cho-lora-dataprocessedsfttrainvaljsonl-tv1), có `gold_position` để kiểm tra.

## 5. Huấn luyện (`lora/train.py`)

| Thành phần | Thiết lập |
|---|---|
| Mô hình nền | `Qwen/Qwen2.5-1.5B-Instruct` (cùng chat template với suy luận) |
| Lượng tử | 4-bit **NF4**, double quantization, compute dtype **fp16** (T4 không có bf16) |
| LoRA | r = 16, α = 32, dropout = 0,05; target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Tối ưu | lr 2e-4, warmup 3%, giảm theo cosine, `paged_adamw_8bit`, 1–2 epoch |
| Batch | batch 4 × gradient accumulation 4 (batch hiệu dụng 16), `max_seq_len` 1024, gradient checkpointing |
| Loss | **Chỉ tính trên phần trả lời của assistant**; token prompt được mask |
| Thư viện | `peft` (LoRA), `trl` (`SFTTrainer`), `bitsandbytes`. **Pin phiên bản** vì API của trl hay thay đổi |
| Đầu ra | Adapter (vài chục MB) ở `outputs/lora/E5.1/`, đẩy lên HF Hub private; log W&B |
| Thời gian ước tính | Khoảng 1–3 giờ trên T4 với 5–10 nghìn mẫu |

Phần nhóm tự cài: chuyển dữ liệu thành SFT (đoạn nhiễu, xáo vị trí, định dạng trích dẫn), cấu hình huấn luyện và đánh giá. Phần dùng thư viện: peft, trl, bitsandbytes. Ghi rõ cả hai trong báo cáo.

## 6. Đánh giá (E5.1)

| So sánh | Chế độ | Metric |
|---|---|---|
| Qwen2.5-1.5B base và Qwen2.5-1.5B + LoRA | oracle và hybrid, trên test1000 | EM, F1, Contain, refusal P/R/F1, false refusal rate, citation acc |
| 1.5B + LoRA và LLM chính (3B hoặc 7B, few-shot) | hybrid | Như trên, cộng độ trễ |
| Ảo giác | E4.1 (điều kiện thứ 3) | Phân bố nhãn, hallucination rate |

Chạy bằng `run_rag.py` với `configs/rag/rag_hybrid_lora.yaml` (`generator.model_id` là base 1.5B, `generator.adapter` là đường dẫn adapter). Dùng **cùng** prompt v1, top-k và tập câu hỏi với E3.x.

## 7. Cấu hình (`configs/lora/qwen2.5-1.5b_qlora.yaml`)

| Khóa | Mặc định |
|---|---|
| `exp_id` | `E5.1` |
| `base_model` | `Qwen/Qwen2.5-1.5B-Instruct` |
| `quantization.load_in_4bit` / `quant_type` / `double_quant` / `compute_dtype` | true / `nf4` / true / `float16` |
| `lora.r` / `alpha` / `dropout` / `target_modules` | 16 / 32 / 0.05 / (danh sách ở mục 5) |
| `train.learning_rate` / `num_epochs` / `warmup_ratio` / `scheduler` | 2e-4 / 1 / 0.03 / `cosine` |
| `train.batch_size` / `grad_accum` / `max_seq_len` / `gradient_checkpointing` / `optim` | 4 / 4 / 1024 / true / `paged_adamw_8bit` |
| `data.train_file` / `val_file` | `data/processed/sft/train.jsonl` / `val.jsonl` |
| `data.n_train` / `unanswerable_ratio` / `n_distractors` / `prompt_version` | 8000 / `null` (giữ như gốc) / 3 / `v1` |
| `output_dir` / `hub.repo_id` | `outputs/lora/E5.1` / _(điền)_ |

## 8. Lệnh chạy dự kiến

```bash
python scripts/lora/build_sft_data.py --config configs/lora/qwen2.5-1.5b_qlora.yaml
python scripts/lora/train_lora.py     --config configs/lora/qwen2.5-1.5b_qlora.yaml        # trên Kaggle (Save & Run All)
python scripts/rag/run_rag.py         --config configs/rag/rag_hybrid_lora.yaml
python scripts/rag/eval_rag.py        --config configs/rag/rag_hybrid_lora.yaml
```

## 9. Kiểm thử

| Test | Nội dung |
|---|---|
| `test_sft_data.py` | `source_qid` thuộc train; câu trả lời của câu không có đáp án đúng nguyên văn câu từ chối; `[i]` khớp `gold_position`; số đoạn nhiễu đúng; vị trí đoạn đúng được xáo (không luôn bằng 1); `messages` dựng ra đúng chat template |
| (slow) smoke train | 10 bước trên 32 mẫu: loss giảm, adapter lưu và nạp lại được |

## 10. Lưu ý kỹ thuật

- **Padding phải** khi huấn luyện, **padding trái** khi sinh. Phải thêm `eos` vào cuối câu trả lời để mô hình biết lúc nào dừng.
- Merge adapter vào mô hình nền 4-bit sẽ bị **mất mát**. Khi suy luận, nạp mô hình nền 4-bit rồi gắn adapter (không merge). Nếu muốn merge thì merge vào bản fp16 (khoảng 3 GB với 1.5B).
- Theo dõi overfitting: loss val tăng, hoặc mô hình từ chối quá nhiều (false refusal rate tăng).
- Không để prompt huấn luyện và prompt đánh giá lệch nhau (cùng `prompt_version`).
- Lưu checkpoint adapter mỗi N bước, vì Kaggle có thể ngắt phiên.

## 11. Definition of Done

- [ ] Dữ liệu SFT đã sinh và test xanh (T2).
- [ ] Adapter E5.1 đã huấn luyện, có trên HF Hub, run W&B được chia sẻ (T3).
- [ ] `results/lora/E5.1.json` đã so sánh base với LoRA (oracle, hybrid) và đã đưa vào E4.1 (T3).
- [ ] Siêu tham số đầy đủ đã đưa vào phụ lục của báo cáo (T4).

## 12. Câu hỏi vấn đáp liên quan

Xem [07 §4](../07-on-tap-van-dap.md#4-tv1-extractive-qa-và-lora), câu 11–14: công thức LoRA, vì sao B khởi tạo bằng 0, NF4 và double quantization, vì sao chỉ tính loss trên phần trả lời, vì sao xáo vị trí đoạn đúng.
