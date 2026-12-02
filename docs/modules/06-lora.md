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
├── train.py                T3   QLoRA (peft + transformers.Trainer), chỉ tính loss trên phần trả lời
└── compare.py              T3   gộp 4 lần đánh giá base/LoRA × hybrid/oracle thành results/lora/E5.1.json
configs/lora/sft_data.yaml               T2   (dữ liệu SFT: số mẫu, đoạn nhiễu, tỉ lệ NoAns)
configs/lora/qwen2.5-1.5b_qlora.yaml     T2–T3
configs/rag/rag_hybrid_lora.yaml         T3   (đánh giá: generator.adapter)
scripts/lora/
├── build_sft_data.py       T2
├── train_lora.py           T3
└── compare_base_lora.py    T3   (CPU) tạo results/lora/E5.1.json, kèm chênh lệch LoRA − base
notebooks/colab/run_lora.ipynb           T3
results/lora/E5.1.json, E5.2.json        T3
tests/test_lora_data.py                  T2
tests/test_lora_train.py                 T3
```

## 4. Dữ liệu SFT (`lora/data.py`)

Lệnh: `python scripts/lora/build_sft_data.py --config configs/lora/sft_data.yaml` (CPU, vài phút).
Đầu ra: `data/processed/sft/{train,val}.jsonl`, kèm `train_stats.json` (thống kê) và
`train_config.yaml` (config đã resolve) cùng thư mục.

1. **Nguồn:** chỉ lấy từ **split train** ViQuAD. Script đọc thêm `val.jsonl`, `test.jsonl` chỉ
   để kiểm tra rò rỉ: không qid nào **và** không pid nào của val/test được có trong pool
   (`check_no_leakage`); `build_sft_split` cũng nhận `forbidden_qids` và báo lỗi nếu có rò rỉ.
2. **Val SFT tách ngay trong train, theo bài viết** (`split_train_for_sft`, dùng lại
   `split_by_title`, `val_title_ratio = 0.05`, khoảng 6/124 bài). Lý do: val ViQuAD đã dùng để
   tune ngưỡng và chọn mô hình QA, test để báo cáo, nên không được đụng; tách theo title để
   câu val SFT không có cùng đoạn văn với câu train SFT, nếu không loss val đánh giá thấp
   overfit. Val SFT lấy 500 mẫu, chỉ để theo dõi loss.
3. **Mỗi mẫu** dùng **cùng template** `prompts.py` v1 (`build_prompt(mode="rag")`) để huấn
   luyện khớp với lúc suy luận:
   - Tài liệu gồm **đoạn đúng** và **k đoạn nhiễu**, `k ~ U{2..4}` cho từng câu. Đoạn nhiễu lấy
     từ top-20 BM25 (`bm25_syllable`, cùng k1/b/tokenizer với E2.1) theo câu hỏi, **dựng lại
     index chỉ trên kho đoạn của train** (index toàn kho có đoạn val/test). Lấy theo thứ tự
     xếp hạng (nhiễu khó trước) sau khi **loại**: đoạn đúng; đoạn **chứa đáp án** (so khớp
     `normalize_answer`, theo ranh giới âm tiết) để không có "đoạn nhiễu nhưng thực ra đúng";
     với câu không có đáp án thì loại thêm đoạn chứa `plausible_answers` và đoạn **cùng bài
     viết** (`noans_exclude_same_doc`), vì câu hỏi bẫy được viết dựa trên bài đó và đoạn khác
     cùng bài có thể trả lời được. Câu không đủ 2 đoạn nhiễu hợp lệ bị bỏ qua (có đếm).
   - **Xáo thứ tự** bằng `Random(f"{seed}:{qid}")` (seed 42) để đoạn đúng không luôn ở `[1]`;
     RNG riêng từng câu nên mẫu của một câu không đổi khi thêm/bớt câu khác.
   - Câu trả lời mẫu: với câu có đáp án là `"<đáp án> [i]"` (i là vị trí đoạn đúng, giống
     few-shot `"1765 [1]"`); với câu không có đáp án là đúng câu
     `"Không tìm thấy thông tin trong tài liệu."`.
   - **Quy ước câu không có đáp án:** vẫn đưa **đoạn gốc** (đoạn câu hỏi được viết dựa trên,
     không chứa đáp án) cộng đoạn nhiễu; `gold_position` là vị trí đoạn gốc, chỉ dùng để kiểm
     tra và phân tích, không xuất hiện trong câu trả lời.
   - `few_shot: false` mặc định (chuỗi ngắn hơn khoảng 250 token; mô hình học định dạng từ
     chính dữ liệu). Khi đánh giá adapter phải đặt `prompt.few_shot` giống lúc tạo dữ liệu.
4. **Kích thước:** 8000 mẫu train (lấy mẫu ngẫu nhiên, seed 42) và 500 mẫu val. Chỉ gọi BM25
   cho câu được chọn.
5. **Tỉ lệ câu không có đáp án** (`data.unanswerable_ratio`): `null` giữ như gốc (~32%, E5.1);
   E5.2 thử 0.15 so với 0.30 bằng `--set` (ghi ra file train khác để không ghi đè).
6. Ghi theo schema [03 §3.8](../03-luong-du-lieu-va-giao-dien.md#38-dữ-liệu-sft-cho-lora-dataprocessedsfttrainvaljsonl-tv1),
   có `gold_position` để kiểm tra. Mọi mẫu qua `validate_sft_example` trước khi ghi.
7. **Lưu ý độ dài:** đoạn ViQuAD trung bình khoảng 180 âm tiết; với 5 đoạn, lượt user có thể
   vượt `max_seq_len = 1024` token. Xem `user_chars` trong `train_stats.json` và đo bằng
   tokenizer Qwen trước khi huấn luyện; nếu vượt thì tăng `max_seq_len` hoặc giảm
   `n_distractors_max`, **không** để bị cắt mất phần câu hỏi/câu trả lời.
   **Đã đo (29/11, `train_lora.py --check-lengths`):** cả chuỗi (system + user + assistant) có
   p50 = 1.237, p99 = 2.083, max = 3.747 token. Với 1.024 thì 6.044/8.000 mẫu (75%) vượt, nên
   chốt `max_seq_len = 2048`: bỏ 101 mẫu train (74 có đáp án, 27 không có đáp án; tỉ lệ gần như
   không đổi) và 1/500 mẫu val. Câu trả lời trung bình chỉ khoảng 16 token, tức khoảng 1,3%
   số token của một mẫu.

| Hàm (`viqa.lora.data`) | Vai trò |
|---|---|
| `passages_from_records` | Gom kho đoạn `{pid: {pid, doc_id, title, text}}` từ bản ghi train |
| `split_train_for_sft` | Tách pool SFT-train/SFT-val theo title |
| `check_no_leakage` | Báo lỗi nếu qid/pid của val/test lọt vào |
| `answer_texts`, `contains_answer` | Đáp án dùng để lọc nhiễu; so khớp sau chuẩn hóa |
| `select_distractors` | Lọc top-k của retriever thành đoạn nhiễu hợp lệ |
| `build_sft_example` | Xáo đoạn, gọi `format_prompt`, thêm lượt assistant, gán `gold_position` |
| `compute_quotas`, `build_sft_split` | Hạn mức có/không đáp án, lấy mẫu và dựng cả split |
| `validate_sft_example` | Kiểm tra schema §3.8, câu từ chối, `[i]` khớp `gold_position` |

Module này thuần: prompt builder (`format_prompt`) và retriever (`retrieve`) được truyền vào dưới
dạng hàm, nên test dùng hàm giả; chỉ `scripts/lora/build_sft_data.py` import
`viqa.generation.prompts` và `viqa.retrieval.bm25`.

Config `configs/lora/sft_data.yaml` (các khóa `data.*`):

| Khóa | Mặc định |
|---|---|
| `source` / `forbidden` | `data/processed/viquad/train.jsonl` / `[val.jsonl, test.jsonl]` |
| `train_file` / `val_file` | `data/processed/sft/train.jsonl` / `val.jsonl` |
| `val_title_ratio` / `n_train` / `n_val` | 0.05 / 8000 / 500 |
| `unanswerable_ratio` | `null` (giữ như gốc) |
| `n_distractors_min` / `n_distractors_max` / `bm25_candidates` | 2 / 4 / 20 |
| `noans_exclude_same_doc` | `true` |
| `retriever_config` | `configs/retrieval/bm25_syllable.yaml` (chỉ dùng mục `bm25`) |
| `prompt_version` / `few_shot` | `v1` / `false` |

## 5. Huấn luyện (`lora/train.py`)

| Thành phần | Thiết lập |
|---|---|
| Mô hình nền | `Qwen/Qwen2.5-1.5B-Instruct` (cùng chat template với suy luận) |
| Lượng tử | 4-bit **NF4**, double quantization, compute dtype **fp16** (T4 không có bf16) |
| LoRA | r = 16, α = 32, dropout = 0,05; target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Tối ưu | lr 2e-4, warmup 3%, giảm theo cosine, `paged_adamw_8bit`, 1–2 epoch |
| Batch | batch 2 × gradient accumulation 8 (batch hiệu dụng 16), `max_seq_len` **2048** (đo ở §4.7; bản đầu ghi 4 × 4 và 1024), `group_by_length`, gradient checkpointing |
| Loss | **Chỉ tính trên phần trả lời của assistant** (câu trả lời + `<\|im_end\|>`); token prompt có nhãn -100. Mẫu dài hơn `max_seq_len` bị **bỏ**, không cắt |
| Thư viện | `peft` (LoRA), `transformers.Trainer`, `bitsandbytes`. Không dùng `trl.SFTTrainer`: tự tạo `labels` đã mask thì `Trainer` là đủ, tránh API trl hay đổi; phiên bản thực tế ghi vào file kết quả |
| Đầu ra | Checkpoint mỗi 100 bước và adapter tốt nhất theo loss val ở `outputs/lora/E5.1/adapter/`, đẩy lên HF Hub private; `results/lora/E5.1_train.json`; log W&B |
| Thời gian ước tính | Khoảng 1–3 giờ trên T4 với 5–10 nghìn mẫu (khoảng 490 bước tối ưu cho 1 epoch) |

**Cách mask loss (`tokenize_sft_example`):** mã hóa hai lần bằng chat template của mô hình:
`prompt_ids` = các lượt trừ assistant cuối, `add_generation_prompt=True` (kết thúc bằng
`<|im_start|>assistant\n`, đúng như lúc suy luận); `full_ids` = toàn bộ hội thoại. `prompt_ids`
phải là tiền tố của `full_ids` (đã kiểm tra với tokenizer Qwen thật trên cả 8.000 mẫu), phần còn
lại là câu trả lời và chỉ phần đó có nhãn. Lý do: câu trả lời chỉ chiếm khoảng 1,3% số token; nếu
tính loss trên cả chuỗi thì gần như toàn bộ gradient đến từ việc học thuộc đoạn văn ViQuAD.

Phần nhóm tự cài: chuyển dữ liệu thành SFT (đoạn nhiễu, xáo vị trí, định dạng trích dẫn), mask loss trên phần trả lời, lọc độ dài, collator, cấu hình huấn luyện và đánh giá. Phần dùng thư viện: peft, transformers (`Trainer`), bitsandbytes. Ghi rõ cả hai trong báo cáo.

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
| `train.batch_size` / `grad_accum` / `max_seq_len` / `gradient_checkpointing` / `optim` | 2 / 8 / 2048 / true / `paged_adamw_8bit` |
| `train.eval_steps` (cũng là save_steps) / `max_steps` | 100 / -1 (> 0 để smoke test) |
| `data.train_file` / `val_file` / `prompt_version` / `few_shot` | `data/processed/sft/train.jsonl` / `val.jsonl` / `v1` / `false` (các khóa tạo dữ liệu nằm ở `sft_data.yaml`, §4) |
| `output_dir` / `results_dir` / `hub.repo_id` | `outputs/lora/E5.1` / `results/lora` / `truongdinh/viqa-qwen2.5-1.5b-qlora-E5.1` |

## 8. Lệnh chạy dự kiến

```bash
python scripts/lora/build_sft_data.py --config configs/lora/sft_data.yaml
python scripts/lora/train_lora.py     --config configs/lora/qwen2.5-1.5b_qlora.yaml --check-lengths   # CPU
python scripts/lora/train_lora.py     --config configs/lora/qwen2.5-1.5b_qlora.yaml        # trên Kaggle (Save & Run All)
python scripts/rag/run_rag.py         --config configs/rag/rag_hybrid_lora.yaml
python scripts/rag/eval_rag.py        --config configs/rag/rag_hybrid_lora.yaml
```

Cả chuỗi trên đã gói trong `notebooks/colab/run_lora.ipynb` (smoke test bằng `SMOKE_STEPS`,
`EVAL_SAMPLE`; bốn lần đánh giá LoRA/base × hybrid/oracle ghi ở đầu `rag_hybrid_lora.yaml`).
Trên Kaggle T4 x2, notebook chạy song song bằng bộ lập lịch nhỏ: mỗi việc là một tiến trình chỉ
thấy một GPU (`CUDA_VISIBLE_DEVICES`). GPU 0 huấn luyện; GPU 1 cùng lúc build index và đánh giá
base (không cần adapter); hai lần đánh giá LoRA chờ huấn luyện xong rồi chia cho hai GPU. Không
để `Trainer` thấy hai GPU: nó sẽ bọc mô hình 4-bit bằng `DataParallel`.

## 9. Kiểm thử

| Test | Nội dung |
|---|---|
| `test_lora_data.py` | Không lọt qid val/test (và báo lỗi khi có); đúng schema §3.8; câu không có đáp án trả lời đúng nguyên văn câu từ chối; `[i]` khớp `gold_position` và đoạn ở vị trí đó là đoạn gốc; số đoạn nhiễu trong 2–4; không đoạn nhiễu nào chứa đáp án; vị trí đoạn đúng được xáo; deterministic theo seed; hạn mức tỉ lệ không đáp án; val SFT tách theo title. Dùng prompt/retriever giả, chạy CPU |
| `test_lora_train.py` | Chỉ câu trả lời (kể cả `<\|im_end\|>`) có nhãn, toàn bộ prompt là -100; câu từ chối cũng được học; mẫu dài hơn `max_seq_len` bị bỏ (không cắt) và được đếm theo loại; template không thỏa tiền tố thì báo lỗi; padding phải với `attention_mask = 0`, `labels = -100`. Dùng tokenizer giả, chạy CPU |
| smoke train (GPU, notebook) | `SMOKE_STEPS = 10`: chạy hết pipeline, adapter lưu được và `run_rag` nạp lại được |

## 10. Lưu ý kỹ thuật

- **Padding phải** khi huấn luyện, **padding trái** khi sinh. Phải thêm `eos` vào cuối câu trả lời để mô hình biết lúc nào dừng.
- Merge adapter vào mô hình nền 4-bit sẽ bị **mất mát**. Khi suy luận, nạp mô hình nền 4-bit rồi gắn adapter (không merge). Nếu muốn merge thì merge vào bản fp16 (khoảng 3 GB với 1.5B).
- Theo dõi overfitting: loss val tăng, hoặc mô hình từ chối quá nhiều (false refusal rate tăng).
- Không để prompt huấn luyện và prompt đánh giá lệch nhau (cùng `prompt_version`).
- Lưu checkpoint adapter mỗi N bước, vì Kaggle có thể ngắt phiên.
- `LLMGenerator` (generation/llm.py, TV3) **chỉ cảnh báo** rồi dùng mô hình nền nếu thiếu `peft`.
  Notebook `run_lora` import `peft` trước khi đánh giá để không ra kết quả "LoRA" mà thật ra là base.
- Lúc suy luận, `LLMGenerator` nạp 4-bit NF4 **không** bật double quantization, còn lúc huấn luyện
  có bật. Double quant chỉ lượng tử lại hằng số scale nên sai khác rất nhỏ, nhưng cần nhớ khi so sánh.

## 11. Definition of Done

- [ ] Dữ liệu SFT đã sinh và test xanh (T2).
- [ ] Adapter E5.1 đã huấn luyện, có trên HF Hub, run W&B được chia sẻ (T3).
- [ ] `results/lora/E5.1.json` đã so sánh base với LoRA (oracle, hybrid) và đã đưa vào E4.1 (T3).
- [ ] Siêu tham số đầy đủ đã đưa vào phụ lục của báo cáo (T4).

## 12. Câu hỏi vấn đáp liên quan

Xem [07 §4](../07-on-tap-van-dap.md#4-tv1-extractive-qa-và-lora), câu 11–14: công thức LoRA, vì sao B khởi tạo bằng 0, NF4 và double quantization, vì sao chỉ tính loss trên phần trả lời, vì sao xáo vị trí đoạn đúng.
