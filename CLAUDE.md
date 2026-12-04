# CLAUDE.md: ViQA-RAG (Đề tài 10, hỏi đáp tiếng Việt bằng Extractive QA và RAG)

File này là hướng dẫn chung cho **Claude Code và cả nhóm** khi làm việc trong repo. Nó chỉ tóm tắt những điều cần nhớ mỗi lần mở repo. Chi tiết nằm trong [docs/](docs/README.md).

## 1. Dự án

- **Môn:** Học sâu. Bài tập lớn của nhóm 3 sinh viên, **Đề tài 10: Hỏi đáp tiếng Việt bằng extractive QA và RAG**. Báo cáo viết tiếng Việt theo template ACL.
- **Hệ thống 1, Extractive QA:** đầu vào là (câu hỏi, đoạn văn), đầu ra là đoạn trích trả lời, hoặc rỗng nếu đoạn văn không chứa đáp án. Nhóm fine-tune **XLM-R** và **PhoBERT** trên **UIT-ViQuAD 2.0** và đánh giá bằng **EM/F1** (tổng, HasAns, NoAns).
- **Hệ thống 2, RAG:** từ câu hỏi và kho tài liệu, retriever (**BM25 nhóm tự cài**, **dense** embedding + FAISS, **hybrid**) lấy các đoạn liên quan, sau đó **LLM mã nguồn mở** sinh câu trả lời **kèm nguồn**. Có hai kho:
  - Các đoạn văn ViQuAD 2.0, dùng để đánh giá định lượng (Recall@k, MRR@10, nDCG@10, EM/F1).
  - **Quy chế đào tạo**, dùng cho chatbot demo, đánh giá bằng 60–90 câu hỏi nhóm tự soạn.
- **Mở rộng:** so sánh BM25/dense/hybrid · đánh giá ảo giác (gán nhãn tay và chấm tự động) · QLoRA cho LLM khoảng 1.5B · chatbot demo bằng Gradio.
- **Phần cứng:** Colab/Kaggle miễn phí (GPU T4 16GB). Container của Claude **không có GPU**, nên trong container chỉ viết code và chạy test nhẹ.
- **Lịch:** làm xong trong 4 tuần (T1–T2 nặng, T3–T4 nhẹ). Hạn nộp chính thức: proposal cuối T1, milestone cuối T3, bản cuối T6. Xem [docs/01-ke-hoach-4-tuan.md](docs/01-ke-hoach-4-tuan.md).

### Trạng thái hiện tại (cập nhật mỗi cuối tuần)

- **Tuần 0 (05/11/2026):** mới có khung thư mục (`.gitkeep`, README) và tài liệu `docs/`. **Chưa có code**, chưa có `requirements.txt`, `pyproject.toml` hay config YAML. Task đầu tiên: `T1-TV2-01` (môi trường), `T1-TV1-01` (dữ liệu), `T1-TV3-01` (smoke test LLM).
- **Tuần 2 (21/11/2026), phần TV1** (nhánh `tv1/qa-xlmr-full`):
  - Xong E1.1–E1.4 và E1.7. Tốt nhất trên test là XLM-R-large (E1.3, F1 72,07). PhoBERT-base hơn XLM-R-base 8,3 F1. Checkpoint ở HF Hub `truongdinh/viqa-*` (private), kèm `null_threshold.json`. Bảng ở [results/README.md](results/README.md).
  - Đã có: n-best và tune τ trên val (`eval_qa.py`), căn chỉnh PhoBERT (`phobert_align`, 98,95% đáp án khôi phục đúng), `QAPredictor`, `ReaderPipeline` (E3.8), code tạo dữ liệu SFT (`lora/data.py`).
  - Notebook `notebooks/colab/run_qa.ipynb` chạy nhiều thí nghiệm song song trên 2 GPU T4.
  - Nhánh TV2/TV3 (retrieval, prompts, RAG pipeline) đã merge vào nhánh TV1; toàn bộ vào `main` qua PR #2 (25/11, TV1 merge, không qua TV2 review).
  - E3.8 (hybrid RRF + reader E1.3) xong trên test1000: F1 63,72, trích nguồn đúng 71,84%, 133 ms/câu. Retriever trúng 631/696 câu HasAns (R@5 90,66%); so với oracle E1.3 trên cùng test1000 (F1 71,58), khoảng cách 7,86 F1 = truy hồi trượt 3,19 + đoạn nhiễu 0,87 + từ chối NoAns kém đi 3,80.
  - Còn mở: câu hỏi quy chế của TV1 (chờ file quy chế), chốt `max_seq_len`/`few_shot` của SFT với TV3, tag `v0.2-tuan2`, TODO(TV1) trong `reports/milestone/section_qa_draft.tex`.
- **29/11/2026, gộp nhánh vào `main`:** TV1 merge trực tiếp `tv2/bm25-inverted-index`, `tv3/week3-hallucination-demo` và `tv1/qa-xlmr-full` vào `main` rồi push (không qua PR/review). Sau merge, `pytest` cho 203 passed, 2 skipped.
  - Xung đột duy nhất ở `scripts/data/prepare_quyche.py`: giữ bản TV2 (`build_qrels` chuyển sang `viqa.data.quyche_qa`). Fallback Điều ngắn của TV3 đã được TV2 xử lý qua `meta.clause_numbers`. `build_qrels` giờ **báo lỗi** khi tham chiếu Điều/Khoản thiếu hoặc mơ hồ, không chỉ cảnh báo như bản TV3.
  - Đã chạy `prepare_quyche.py` trên file quy chế thật (`data/raw/quyche/`, sha256 khớp bản TV2): 145 chunk, 60 qrels; mọi câu có đáp án đều ánh xạ được chunk, kết quả trùng bản TV2 đã commit.
- **29/11/2026, E5.1 QLoRA (T3-TV1-01/02), code xong, chưa chạy GPU:** `lora/train.py` (mask loss chỉ trên câu trả lời, bỏ mẫu quá dài, `transformers.Trainer` thay `trl`), `scripts/lora/train_lora.py`, `configs/lora/qwen2.5-1.5b_qlora.yaml`, `configs/rag/rag_hybrid_lora.yaml`, `notebooks/colab/run_lora.ipynb`, `tests/test_lora_train.py`.
  - Đã chốt `max_seq_len = 2048` (batch 2 × accum 8) bằng số đo: với 1024 thì 75% mẫu SFT vượt; 2048 bỏ 101/8000 mẫu. `few_shot` giữ `false`. Cần báo TV3.
  - Đã chạy xong ngày 02/12/2026 (xem mục 02/12 bên dưới).
- **29/11/2026, bộ câu hỏi quy chế v3 (85 câu):** thêm 25 câu TV1 (`qc_q061`–`qc_q085`, 21 có đáp án, 4 NoAns, soạn có hỗ trợ AI, cần khai báo trong báo cáo). Audit `quyche85-v3` qua `audit_questions`; `prepare_quyche` ra 85 qrels; `expected_questions: 85` trong `configs/retrieval/week3.yaml`.
  - E6.1 v3 `partial`: BM25 R@1 87,50% trên 72 HasAns (câu cũ 82,35% như v2, câu TV1 100%, tức câu TV1 quá sát từ ngữ văn bản). Kết quả 60 câu giữ ở `results/retrieval/E6.1_quyche60_v2.json`.
  - E6.1 dense/hybrid đã hoàn tất trong lượt nhập TV2 85 câu (xem cập nhật TV2 cuối file). Còn mở: E6.2 (TV3) chạy lại trên 85 câu bằng GPU và chấm tay 2 người; cân nhắc diễn đạt lại câu TV1 cho khó hơn.
- **02/12/2026, tuần 3 phần TV1, thí nghiệm GPU xong** (commit thẳng vào `main`):
  - **E5.1** (test1000): LoRA so với base 1.5B, hybrid F1 31,43 → 49,67, oracle 41,68 → 63,60, trích nguồn đúng hybrid 22,84 → 49,71. Ở hybrid, mức tăng chủ yếu do biết từ chối (NoAns 14,47 → 69,74; HasAns F1 chỉ +2,06), đổi lại từ chối sai 5,6% → 39,08%. Adapter `truongdinh/viqa-qwen2.5-1.5b-qlora-E5.1` (private); bảng gộp bằng `scripts/lora/compare_base_lora.py` → `results/lora/E5.1.json`.
  - **E1.5** (val, XLM-R-base 1 epoch): 6 cấu hình chỉ trong 54,30–55,22, mặc định 384×128 tốt nhất. **E1.6** (val): PhoBERT có tách từ 70,90, không tách từ 66,44, chênh lệch nằm ở NoAns.
  - Phân tích lỗi QA: `evaluation/error_analysis.py` + `scripts/eval/error_analysis.py`; E1.3 test ra `results/qa/E1.3_breakdown.json` (ví dụ lỗi có văn bản ViQuAD chỉ ở `outputs/`).
  - Kaggle đã lên **transformers v5**: `apply_chat_template(tokenize=True)` trả dict; `TrainingArguments` bỏ `warmup_ratio`, `group_by_length`. `lora/train.py` tự nhận phiên bản (`chat_template_ids`, `compat_training_kwargs`). Eval khi train phải dùng `eval_batch_size: 1` (logits fp32 × vocab 151.936 gây OOM ở batch 4).
  - Runner `run_lora.ipynb` chạy song song trên T4×2 (train GPU 0; index + eval base GPU 1); mỗi tiến trình chỉ thấy một GPU. Output Kaggle tải về nên giải nén vào `outputs/kaggle/`, không vào `results/`.
  - `batch1_tv1.csv` (74/74) do LLM (Claude) gán theo quyết định của TV1, có ghi nguồn ở docs/04 §8 và cột `note` `[LLM]`; TV1 cần rà lại và báo TV2, TV3.
  - **03/12/2026:** E1.8 (phobert-base v1, cấu hình E1.2) test F1 69,65, thấp hơn v2 1,23 →
    dữ liệu pretrain giải thích phần lớn khoảng cách E1.2/E1.4; đã đưa vào milestone. Milestone có
    thêm so sánh với 7B (E3.4/E3.5, lưu ý 7B dùng few-shot), số liệu phần TV1 đã đối chiếu khớp
    `results/`. Khung báo cáo cuối ở `reports/final/` (nháp Đóng góp và Khai báo AI). Milestone
    phần thân khoảng 4,2 trang khi chưa ghép TV2/TV3 → phải cắt.
  - **03/12/2026, E4.1 vào `main`** (squash nhánh `tv3/week4-report-demo`, TV1 merge, không qua
    PR): 120 mẫu (60 E3.1 + 60 E3.4), 50 mẫu chung, Fleiss κ = 0,948. Tỉ lệ ảo giác E3.1 68,42%,
    E3.4 31,25%; lỗi chính của E3.4 là mâu thuẫn ngữ cảnh. Nhãn TV1 do LLM gán nên κ với TV1
    (TV1–TV3 = 1,0) phải ghi chú trong báo cáo. E4.2, E4.3, E6.2 vẫn chưa có kết quả.
  - Còn mở: gửi `outputs/rag/E5.1-lora-hybrid/test.jsonl` cho TV3 (đợt 2); báo TV3 `max_seq_len = 2048` và `eval_rag.py` hard-code `owner: "tv3"`; CI bootstrap chờ `evaluation/stats.py` (TV2); nộp milestone, tag `v0.3-milestone`.

## 2. Thành viên và phân công

| | Họ tên (MSSV) | Vai trò | Module phụ trách | Review code của |
|---|---|---|---|---|
| TV1 | Đinh Văn Trường (24022478) | QA và fine-tuning | `data/viquad`, `qa/`, `lora/`, `evaluation/qa_metrics`, `rag/reader_pipeline` | TV3 |
| TV2 | Đỗ Duy Hưng (24022346) | Retrieval và hạ tầng | `common/`, `text/`, `data/{corpus,quyche,chunking}`, `retrieval/`, `evaluation/retrieval_metrics`, `scripts/report/` | TV1 |
| TV3 | Nguyễn Tiến Hoan (24022334) | LLM, RAG và demo | `generation/`, `rag/pipeline`, `evaluation/{rag_metrics,hallucination}`, `app/`, `reports/` (thiết lập) | TV2 |

Báo cáo (proposal, milestone, bản cuối) do **TV1 viết và biên tập toàn bộ**; TV2, TV3 cung cấp nội dung kỹ thuật và số liệu phần mình. Slide do TV3 điều phối.

**Trưởng nhóm: TV1.** Mọi thay đổi vào `main` (code, config, docs, báo cáo, kết quả) đều phải được **TV1 duyệt**. Chỉ TV1 bấm merge. PR của TV2 và TV3 cần hai lượt duyệt: reviewer theo vòng và TV1 (khi reviewer theo vòng đã là TV1 thì chỉ cần một). PR của chính TV1 do TV2 review; TV1 chỉ merge sau khi TV2 approve. Quy định này được thực thi bằng `.github/CODEOWNERS` cùng branch protection. Chi tiết: [docs/05 §3](docs/05-quy-trinh-lam-viec-nhom.md#3-pull-request-và-review).

## 3. Bản đồ repo (tóm tắt)

```
src/viqa/        TOÀN BỘ logic (package `viqa`): common, text, data, qa, retrieval, generation, rag, lora, evaluation
scripts/         CLI mỏng: đọc --config, gọi src/viqa, ghi outputs/ và results/
configs/         YAML cho từng thí nghiệm (có exp_id, kế thừa configs/base.yaml)
data/            raw/ interim/ processed/ (KHÔNG commit) · samples/ manual/ (file nhỏ, có commit)
notebooks/       EDA, phân tích, runner Kaggle/Colab. Không chứa logic chính
tests/           pytest chạy trên CPU với data/samples và tests/fixtures
results/         kết quả NHỎ có commit (metric json, bảng, hình, nhãn tay) và sổ đăng ký thí nghiệm
outputs/         (gitignore) checkpoint, index FAISS, prediction lớn
app/             demo Gradio · reports/: LaTeX ACL · slides/
docs/            kế hoạch, cấu trúc, schema, đặc tả module, báo cáo, vấn đáp
```

Cây đầy đủ và vai trò từng file: [docs/02-cau-truc-thu-muc.md](docs/02-cau-truc-thu-muc.md).

## 4. Lệnh thường dùng

Đây là các lệnh **dự kiến**; cập nhật lại khi file tương ứng được tạo.

```bash
pip install -r requirements.txt && pip install -e .     # cài đặt (T1-TV2-01)
pytest -q                                               # test (CPU, dữ liệu mẫu)
ruff check . && ruff format .                           # lint và format
python scripts/data/prepare_viquad.py --config configs/base.yaml
python scripts/qa/train_qa.py --config configs/qa/xlmr_base.yaml --set train.num_epochs=1
python scripts/retrieval/build_index.py --config configs/retrieval/bm25_syllable.yaml
python scripts/retrieval/eval_retrieval.py --config configs/retrieval/hybrid_rrf.yaml
python scripts/rag/run_rag.py --config configs/rag/rag_hybrid.yaml
python scripts/report/make_tables.py
python app/app.py --config configs/demo/demo.yaml
```

## 5. Quy ước code

- Python ≥ 3.10. Identifier viết tiếng Anh dạng `snake_case`. Comment và docstring viết **tiếng Việt có dấu** (UTF-8). Hàm public có type hints.
- Logic đặt trong `src/viqa`. `scripts/` chỉ parse tham số rồi gọi hàm. `notebooks/` chỉ dùng cho EDA, phân tích hoặc chạy script trên Kaggle/Colab.
- Không hard-code siêu tham số hay đường dẫn. Dùng `configs/*.yaml` (ghi đè bằng `--set khóa=giá_trị`) và `viqa.common.paths`.
- Mỗi lần chạy dùng seed cố định (mặc định 42). Lưu config đã resolve, git commit hash và link W&B vào file kết quả.
- Đọc và ghi dữ liệu đúng **schema trong [docs/03](docs/03-luong-du-lieu-va-giao-dien.md)** (JSONL UTF-8, `ensure_ascii=False`). Muốn đổi schema hoặc giao diện thì mở PR riêng, cập nhật docs/03 và báo cả nhóm.
- Kết quả nhỏ ghi vào `results/<module>/<exp_id>.json` và thêm một dòng vào [results/README.md](results/README.md). File lớn để ở `outputs/` hoặc HF Hub/Drive, kèm link.
- Dùng `ruff` để lint và format (dòng tối đa 100 ký tự). Mọi hàm xử lý dữ liệu và mọi metric phải có test pytest.
- Git: nhánh đặt tên `tvX/<module>-<mo-ta>`; commit theo Conventional Commits (`feat`, `fix`, `docs`, `exp`, `test`, `refactor`, `chore`); PR phải có reviewer theo vòng **và được trưởng nhóm (TV1) duyệt**, chỉ TV1 merge. Commit nhỏ và đều đặn vì điểm Quá trình chấm lịch sử commit. **Mỗi commit chỉ làm một việc** và vẫn qua test, để dễ debug bằng `git bisect`/`git revert`; khi gợi ý commit, Claude chia thay đổi thành nhiều commit nhỏ theo từng việc. Chi tiết: [docs/05](docs/05-quy-trinh-lam-viec-nhom.md).

## 6. Các lỗi kỹ thuật dễ mắc

- **Unicode tiếng Việt:** luôn chuẩn hóa **NFC** và thống nhất vị trí dấu thanh (vd. `hoà` → `hòa`) trước khi so khớp, đánh index BM25 hay tính EM/F1. Mọi nơi dùng chung `viqa.text.normalize`.
- **PhoBERT:** input phải được **tách từ** bằng VnCoreNLP RDRSegmenter (cần Java). Tối đa **256 token**. Tokenizer của PhoBERT là loại chậm, **không có `offset_mapping`**, nên phải tự căn chỉnh ký tự ↔ từ ↔ subword ([docs/modules/03](docs/modules/03-extractive-qa.md)). XLM-R có fast tokenizer với `offset_mapping` và nhận tối đa 512 token.
- **ViQuAD 2.0 có câu hỏi không có đáp án:** nhãn trỏ về token CLS. Mô hình trả rỗng khi null score vượt ngưỡng; ngưỡng được tune trên **val**. Luôn báo cáo HasAns và NoAns riêng.
- **Chia dữ liệu:** tập val được tách từ train **theo bài viết (title)** để không rò rỉ ngữ cảnh. Tập test là dev chính thức (khi test chính thức không có nhãn). **Không tune bất cứ thứ gì trên test.**
- **Dense retrieval:** multilingual-e5 cần tiền tố `"query: "` và `"passage: "`. vietnamese-bi-encoder cần input đã tách từ. Chuẩn hóa vector rồi dùng inner product (lúc đó tương đương cosine).
- **GPU T4:** không hỗ trợ bf16 và FlashAttention-2. Dùng fp16 hoặc 4-bit NF4 (bitsandbytes), `attn_implementation="sdpa"`, batch nhỏ kết hợp gradient accumulation. Lưu checkpoint thường xuyên vì phiên Kaggle/Colab có thể bị ngắt.
- **Đánh giá LLM:** dùng greedy decoding (`do_sample=False`). Prompt phải có version (`generation/prompts.py`) và luôn ghi lại `prompt_version` cùng model id. Câu từ chối chuẩn: **"Không tìm thấy thông tin trong tài liệu."**

## 7. Liêm chính học thuật (bắt buộc theo đề)

- **Không commit** dữ liệu thật, trọng số hay index (`.gitignore` đã chặn). UIT-ViQuAD có giấy phép riêng, không được phân phối lại. `data/samples/` là mẫu nhỏ **do nhóm tự soạn**.
- Code tham khảo phải ghi nguồn ngay tại chỗ (`# Adapted from <url>`) và liệt kê lại trong báo cáo.
- Báo cáo phải ghi rõ **phần nhóm tự cài**: BM25, span head và loss, tiền/hậu xử lý QA, căn chỉnh span cho PhoBERT, fusion hybrid, pipeline RAG, các metric, đánh giá ảo giác. Đồng thời ghi rõ **phần dùng thư viện**: transformers, sentence-transformers, FAISS, peft/trl, bitsandbytes, Gradio...
- Code được kiểm tra bằng MOSS/JPlag, so với các nhóm khác và với các repo phổ biến. **Không chép repo có sẵn.**
- Việc dùng AI (kể cả Claude) được khai báo trong mục "Khai báo sử dụng công cụ AI" của báo cáo (TV1 phụ trách).

## 8. Claude nên làm việc thế nào trong repo này

- Trả lời bằng **tiếng Việt**, giữ thuật ngữ tiếng Anh khi cần.
- Mục tiêu là để **thành viên hiểu code**. Vấn đáp chiếm 30% điểm và giảng viên có thể hỏi bất kỳ đoạn code nào, kể cả đoạn do AI viết. Vì vậy hãy giải thích lý do thiết kế, công thức và các trường hợp biên, rồi gợi ý câu hỏi vấn đáp liên quan ([docs/07](docs/07-on-tap-van-dap.md)).
- Ưu tiên thay đổi nhỏ, đúng phạm vi task (ID ở [docs/01](docs/01-ke-hoach-4-tuan.md)), dễ review. Không tự ý viết lại module của người khác.
- Khi thêm, đổi hoặc xóa file/thư mục, cập nhật [docs/02-cau-truc-thu-muc.md](docs/02-cau-truc-thu-muc.md) và doc module tương ứng trong [docs/modules/](docs/modules/README.md).
- Không tự đổi schema dữ liệu hay giao diện module ([docs/03](docs/03-luong-du-lieu-va-giao-dien.md)). Nếu cần thì đề xuất trước.
- Không chạy huấn luyện hay suy luận nặng trong container. Thay vào đó viết script và notebook runner để chạy trên Kaggle/Colab. Test phải chạy được trên CPU với dữ liệu mẫu.
- **Không commit hộ.** Claude không được chạy `git commit`, `git push`, `git merge` hay tạo/merge PR (`gh pr create`, `gh pr merge`), kể cả khi được nhờ. Chỉ sửa file trong working tree, sau đó tóm tắt thay đổi và gợi ý commit message (Conventional Commits) để thành viên **tự đọc diff và tự commit** bằng tài khoản của mình. Lý do: lịch sử commit là bằng chứng đóng góp cá nhân cho điểm Quá trình, và người commit phải hiểu, chịu trách nhiệm về code đó. Lệnh git chỉ đọc (`status`, `diff`, `log`) thì được dùng. Xem [docs/05 §7](docs/05-quy-trinh-lam-viec-nhom.md#7-liêm-chính-học-thuật).
- Không đưa secrets (`HF_TOKEN`, `WANDB_API_KEY`, `kaggle.json`) vào repo. Dùng `.env` (đã ignore) hoặc Secrets của Kaggle/Colab.

## 9. Tài liệu chi tiết

| File | Nội dung |
|---|---|
| [docs/00-tong-quan-de-tai.md](docs/00-tong-quan-de-tai.md) | Đề bài, checklist yêu cầu tối thiểu và mở rộng, tiêu chí chấm, quy định, thuật ngữ |
| [docs/01-ke-hoach-4-tuan.md](docs/01-ke-hoach-4-tuan.md) | Kế hoạch theo ngày, phân công, DoD, rủi ro, ngân sách GPU |
| [docs/02-cau-truc-thu-muc.md](docs/02-cau-truc-thu-muc.md) | Cây thư mục đầy đủ, vai trò từng thư mục và file, quy tắc đặt tên |
| [docs/03-luong-du-lieu-va-giao-dien.md](docs/03-luong-du-lieu-va-giao-dien.md) | Luồng dữ liệu, schema JSONL, giao diện giữa các module |
| [docs/04-thi-nghiem-va-danh-gia.md](docs/04-thi-nghiem-va-danh-gia.md) | Ma trận thí nghiệm, metric, W&B, giao thức đánh giá ảo giác |
| [docs/05-quy-trinh-lam-viec-nhom.md](docs/05-quy-trinh-lam-viec-nhom.md) | Git, PR, họp nhóm, secrets, liêm chính |
| [docs/06-bao-cao-acl-va-thuyet-trinh.md](docs/06-bao-cao-acl-va-thuyet-trinh.md) | Báo cáo ACL, slide, demo |
| [docs/07-on-tap-van-dap.md](docs/07-on-tap-van-dap.md) | Ngân hàng câu hỏi vấn đáp |
| [docs/08-tai-lieu-tham-khao.md](docs/08-tai-lieu-tham-khao.md) | Bài báo cần đọc, BibTeX |
| [docs/modules/](docs/modules/README.md) | Đặc tả chi tiết từng module và file |

### TV2 tuần 2 — hoàn tất code và ma trận retrieval, 26/11/2026

Đã pull main e5bf331, hoàn thiện dense/hybrid/factory/quy chế/Makefile/CI và sửa Kaggle OOM bằng batch nhỏ, fp16 từ đầu, checkpoint, metric streaming, notebook gọn + ZIP riêng. Đã kiểm thử CPU và nhận đủ kết quả Kaggle E2.4–E2.8 val/test, 3 alpha trial và 2 smoke quy chế. Tất cả 15 JSON khớp metric tái tính; 4 dense index hợp lệ.

Chọn BGE-M3 và hybrid weighted alpha=0,5 chỉ trên val. Test hybrid R@10=94,55%, MRR@10=81,61%. Dùng configs/retrieval/dense_best.yaml và hybrid_best.yaml cho tích hợp tiếp; các config gốc vẫn giữ để tái lập kết quả cũ. Kho quy chế 51 Điều/145 chunk, có BM25/dense index và bộ 60 qrels đã đối chiếu nguồn ngày 27/11/2026 (51 HasAns/9 NoAns). T2-TV2-01–07 hoàn tất về code, dữ liệu và thí nghiệm; CI/PR của cả nhóm là bước tích hợp tiếp theo, không phải phần dữ liệu TV2 còn thiếu. Chi tiết ở docs/tv2-week2-status.md.

### TV2 tuần 3 — hoàn tất đầu việc chính 27/11/2026

Theo yêu cầu mới của người dùng, chỉ sửa working tree và hướng dẫn tự commit; không git add/commit/push. Giữ notebook Lab08_Dot_Product.ipynb ngoài phạm vi.

Đã có E2.9 (24 BM25 grid) và E2.10 (21 fusion replay), val only; curve test cố định tuần 2, mẫu 50/208 miss đã đối chiếu nguồn bằng AI, E6.3 ba cách chia chunk BM25. Stopwords=True nay lọc 20 từ chức năng thật, không còn no-op. E6.1 đủ BM25/BGE-M3/hybrid, đã kiểm chứng lại metric và hash từ ZIP GPU. Theo Điều trên 51 HasAns: R@1=82,35/92,16/94,12%, R@10 đều 100%, MRR@10=89,62/94,61/96,41%. Reranker E2.11 tùy chọn chưa chạy. Xem docs/tv2-week3-status.md.

### TV2 03/12/2026 — tái lập và báo cáo cuối

Nhánh tv2/week4-reproducibility dựa origin/main 2d75bea; giữ 15 sửa nhãn TV2 theo review từ 18c35d6 (chưa merge main). Đã có viqa.reporting + make_tables/make_figures cho mọi module có số liệu, ledger và SHA nguồn, bootstrap_ci/paired_bootstrap, nội dung retrieval/Limitations cho final. Ruff toàn src/scripts/app/tests đạt; pytest 265 passed. Code cleanup chỉ format, bỏ biến/import thừa và giữ chuỗi prompt/giao diện; không đổi siêu tham số thí nghiệm. Tuần 3 v2 và v3 85 câu đều complete sau khi kiểm chứng ZIP GPU; hybrid v3 R@1=95,83%, R@10=100%, MRR@10=97,45% trên 72 HasAns. E6.3 đã chạy v3, giữ snapshot v2. Xem docs/tv2-week4-status.md. Không tự commit/push/tag.
