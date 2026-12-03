# 02. Cấu trúc thư mục và file

> Ký hiệu: **[có]** là đã tồn tại trong repo · `Tn·TVx` là file sẽ được tạo ở tuần n, do người x phụ trách · **(ignore)** là bị `.gitignore`, không commit.
> Khi thêm, đổi hoặc xóa file/thư mục, **cập nhật file này** và doc module tương ứng trong cùng PR.

## 1. Nguyên tắc tổ chức

1. **Logic nằm trong `src/viqa/`** (src-layout, cài bằng `pip install -e .`). Mọi thứ khác (`scripts/`, `app/`, `notebooks/`) chỉ gọi package.
2. **Script mỏng, config tách riêng.** Mỗi lần chạy là một lệnh `script + --config configs/....yaml`. Siêu tham số không nằm trong code.
3. **Dữ liệu và đầu ra lớn không vào git.** `data/raw|interim|processed` và `outputs/` đều bị ignore. Chỉ những file nhỏ do nhóm tự tạo (`data/samples`, `data/manual`) và kết quả nhỏ (`results/`) được commit.
4. **`results/` là nguồn số liệu cho báo cáo.** Bảng và hình trong `reports/` được sinh từ `results/` bằng `scripts/report/`.
5. **Notebook không chứa logic chính.** Notebook chỉ dùng cho EDA, phân tích và runner trên Kaggle/Colab.
6. **Tài liệu sống cùng code.** `docs/` mô tả đúng trạng thái hiện tại; mỗi module có một doc trong `docs/modules/`.

## 2. Cây thư mục đầy đủ

```
viqa-rag/
├── CLAUDE.md                          [có]   hướng dẫn chung cho Claude Code và nhóm
├── README.md                          [có]   giới thiệu, thành viên, bắt đầu nhanh
├── .gitignore                         [có]   chặn dữ liệu, outputs, trọng số, secrets, file phụ LaTeX
├── requirements.txt                   T1·TV2 thư viện + phiên bản đã kiểm tra trên Kaggle/Colab
├── pyproject.toml                     T1·TV2 package viqa (src-layout), cấu hình ruff + pytest
├── .env.example                       T1·TV2 mẫu biến môi trường (HF_TOKEN, WANDB_*, VNCORENLP_DIR)
├── Makefile                           T2·TV2 lệnh tắt: setup, lint, test, data, index, rag, tables, demo
├── .github/
│   ├── CODEOWNERS                     [có]   TV1 (lead) là chủ toàn repo → mọi PR cần TV1 duyệt
│   ├── pull_request_template.md       T1·TV2 checklist khi mở PR
│   └── workflows/ci.yml               T2·TV2 (tùy chọn) ruff + pytest trên CPU
│
├── configs/                           [có]   cấu hình thí nghiệm (YAML)
│   ├── README.md                      [có]
│   ├── hallucination/                 [có]   E4.2_nli, E4.2_llm, E4.3_refusal (.yaml)                        T4·TV3
│   ├── base.yaml                      T1·TV2 seed, đường dẫn, W&B, thiết bị
│   ├── qa/                            [có]   xlmr_base, xlmr_large, phobert_base, phobert_large,
│   │                                         phobert_base_v1 (E1.8)      T1–T4·TV1
│   ├── retrieval/                     [có]   bm25_syllable, bm25_word, dense_me5_base, dense_bge_m3,
│   │                                         dense_vi_biencoder, hybrid_rrf, hybrid_weighted, rerank_bge      T1–T3·TV2
│   ├── rag/                           [có]   closed_book, rag_bm25, rag_dense, rag_hybrid, rag_oracle,
│   │   │                                     reader_hybrid, rag_hybrid_lora, rag_quyche (.yaml)              T1–T3·TV3
│   │   │                                     rag_quyche_v3 (E6.2, 85 câu, hybrid, 7B), rag_quyche_v3_cpu_lora (1.5B + LoRA, CPU)  T4·TV1
│   │   └── subsets/test1000_qids.txt  T2·TV3 danh sách 1.000 qid test dùng chung cho mọi thí nghiệm RAG
│   ├── lora/                          [có]   sft_data (T2), qwen2.5-1.5b_qlora (.yaml)                        T2–T3·TV1
│   └── demo/                          [có]   demo.yaml                                                        T2·TV3
│
├── data/                              [có]
│   ├── README.md                      [có]   nguồn, giấy phép, data card, lịch sử phiên bản
│   ├── raw/                           (ignore) viquad2/ (JSON gốc), quyche/ (PDF/DOCX gốc)
│   ├── interim/                       (ignore) văn bản đã chuẩn hóa/tách từ, text trích từ PDF
│   ├── processed/                     (ignore)
│   │   ├── viquad/                    train.jsonl, val.jsonl, test.jsonl                     T1·TV1
│   │   ├── corpus/                    viquad_corpus.jsonl (T1·TV2), quyche_corpus.jsonl (T2·TV2)
│   │   ├── qrels/                     viquad_val.jsonl, viquad_test.jsonl, quyche_test.jsonl  T1–T2·TV2
│   │   └── sft/                       train.jsonl, val.jsonl (dữ liệu LoRA)                  T2·TV1
│   ├── samples/                       [có]   (commit) README.md (nguồn), viquad_sample, corpus_sample, qrels_sample, quyche_sample (.jsonl)  T1·TV1+TV2
│   └── manual/                        [có]   (commit) quyche_qa_test.jsonl (85 câu hỏi quy chế tự soạn)                 T2·cả nhóm
│
├── src/viqa/                          [có]   package Python chính
│   ├── README.md                      [có]
│   ├── __init__.py                    T1·TV2
│   ├── common/                        [có]   __init__, config, io, paths, seed, tracking, timing (.py)        T1·TV2
│   ├── text/                          [có]   __init__, normalize, segment, tokenize (.py) + resources/stopwords_vi.txt  T1·TV2
│   ├── data/                          [có]   __init__, viquad (TV1), corpus, quyche, chunking (TV2)           T1–T2
│   ├── qa/                            [có]   __init__, preprocess, phobert_align, model, train, postprocess, predictor, sweep  T1–T2·TV1
│   ├── retrieval/                     [có]   __init__, base, bm25, dense, hybrid, rerank, factory             T1–T3·TV2
│   ├── generation/                    [có]   __init__, llm, prompts, postprocess                              T1–T2·TV3
│   ├── rag/                           [có]   __init__, pipeline (TV3), reader_pipeline (TV1)                  T2
│   ├── lora/                          [có]   __init__, data, train, compare                                   T2–T3·TV1
│   └── evaluation/                    [có]   __init__, qa_metrics (TV1), retrieval_metrics (TV2), rag_metrics (TV3),
│                                             hallucination (TV3), error_analysis (TV1+TV2), stats (TV2),
│                                             manual_grading (TV1, bảng chấm tay E6.2)                         T1–T4
│
├── scripts/                           [có]   CLI mỏng
│   ├── README.md                      [có]
│   ├── data/                          [có]   download_viquad, prepare_viquad (TV1), build_corpus, prepare_quyche (TV2)
│   ├── qa/                            [có]   train_qa, eval_qa, predict_qa, merge_sweep                       TV1
│   ├── retrieval/                     [có]   build_index, search, eval_retrieval                              TV2
│   ├── rag/                           [có]   run_rag, eval_rag, sample_for_annotation (TV3), run_reader, grade_sheet (TV1),
│   │                                         eval_refusal (E4.3), run_auto_judge (E4.2: NLI/LLM-judge)
│   ├── lora/                          [có]   build_sft_data, train_lora, compare_base_lora                    TV1
│   ├── eval/                          [có]   eval_hallucination (TV3), error_analysis (TV1)
│   └── report/                        [có]   make_tables, make_figures                                        TV2
│
├── notebooks/                         [có]
│   ├── README.md                      [có]
│   ├── eda/                           [có]   01_tv1_eda-viquad, 02_tv2_eda-quyche (.ipynb)
│   ├── analysis/                      [có]   10_tv1_qa-error-analysis, 20_tv2_retrieval-analysis, 30_tv3_rag-hallucination
│   └── colab/                         [có]   00_template_runner, run_qa, run_retrieval, run_rag, run_lora, run_demo,
│                                             run_e62_quyche (E6.2 trên GPU, TV1), run_e42_llm_judge (E4.2 LLM-judge)
│
├── tests/                             [có]   pytest (CPU, dữ liệu mẫu)
│   ├── conftest.py                    T1·TV2 fixture dùng chung, tắt W&B
│   ├── fixtures/                      [có]   tiny_viquad.jsonl, tiny_corpus.jsonl, tiny_qrels.jsonl, quyche_snippet.txt
│   └── test_*.py                      T1–T3  danh sách ở mục 3.7
│
├── app/                               [có]   demo Gradio
│   ├── README.md                      [có]
│   ├── app.py, backend.py             T2–T4·TV3
│   └── assets/                        [có]   examples.json
│
├── results/                           [có]   kết quả NHỎ có commit + sổ đăng ký thí nghiệm
│   ├── README.md                      [có]   sổ đăng ký thí nghiệm
│   ├── qa/ retrieval/ rag/ lora/      [có]   E*.json, llm_smoke_test.md, lora/sft_data_v1.md
│   │   └── rag/annotations/           [có]   E6.2_<exp_id>_{llm,human}.csv (bảng chấm tay E6.2)        T4·TV1
│   ├── hallucination/                 [có]   guideline.md, sample_qids.txt, E4.*.json
│   │   └── annotations/               [có]   batch*_tv*.csv (nhãn tay), key_batch*.csv
│   ├── figures/                       [có]   *.pdf / *.png cho báo cáo (recall_at_k, qa_f1_by_question_type, qa_outcomes_e1.6)
│   └── tables/                        [có]   *.tex / *.csv cho báo cáo; v1_summary.md (bảng v1 điền tay, T2·TV1)
│
├── outputs/                           (ignore, tự sinh) qa/, retrieval/, rag/, lora/, cache/
│
├── reports/                           [có]   báo cáo LaTeX theo template ACL
│   ├── README.md                      [có]
│   ├── shared/                        [có]   acl.sty, acl_natbib.bst, references.bib, figures/, tables/
│   ├── proposal/                      [có]   main.tex, latexmkrc (XeLaTeX), NhomXX_DeTai10_Proposal.pdf     T1·TV1
│   ├── milestone/                     [có]   main.tex, latexmkrc, NhomXX_DeTai10_Milestone.pdf; section_*_draft.tex     T3·TV1
│   ├── giai-thich/                    [gitignore] tài liệu giải thích cá nhân của TV1, chỉ có ở máy local   T2·TV1
│   └── final/                         [có]   khung main.tex (\input từng mục), latexmkrc (XeLaTeX, dùng ../shared); NhomXX_DeTai10.pdf   T4·TV1
│       └── sections/                  [có]   mỗi mục một file, đầu file ghi người cung cấp nội dung (docs/06 §5)
│           ├── 00_abstract.tex · 01_introduction.tex · 02_related_work.tex · 03_method.tex   (khung, TODO)
│           ├── 04_experiments.tex · 05_analysis.tex · 06_conclusion.tex                       (khung, TODO)
│           ├── 07_limitations.tex           Hạn chế (TV2), không tính 8 trang                (khung, TODO)
│           ├── 08_contributions.tex         Đóng góp thành viên, bảng kèm % (TV1)            (nháp, chờ điền %)
│           ├── 09_ai_declaration.tex        Khai báo sử dụng công cụ AI (TV1)                (nháp)
│           └── 10_appendix.tex              Phụ lục (cả nhóm)                                 (khung, TODO)
│
├── slides/                            [có]   slide thuyết trình và demo (T4·TV3)
│   ├── README.md                            Dàn ý 12 slide, người trình bày, link video
│   ├── main.tex                             Nguồn Beamer (hình lấy từ ../reports/shared/figures) (có)
│   ├── latexmkrc                            latexmk dùng XeLaTeX                              (có)
│   ├── main.pdf                             Bản biên dịch; nộp với tên NhomXX_DeTai10_slides.pdf (có)
│   └── demo_script.md                       Kịch bản demo: 5 câu hỏi, chế độ CPU, video     (có)
│
└── docs/                              [có]   tài liệu dự án
    ├── README.md, 00…08 (*.md)
    └── modules/                       README.md, 01…08 (*.md)
```

Hiện các thư mục lá chỉ chứa `.gitkeep` (git không lưu thư mục rỗng). Xóa `.gitkeep` khi thư mục đã có file thật, **trừ** `data/raw`, `data/interim`, `data/processed`: ba thư mục này luôn giữ `.gitkeep` vì nội dung thật bị ignore.

## 3. Vai trò từng thư mục

### 3.1 Thư mục gốc

| File | Vai trò | Người | Tuần |
|---|---|---|---|
| `CLAUDE.md` | Tóm tắt dự án, quy ước, các lỗi dễ mắc, liêm chính, cách Claude hỗ trợ. Cập nhật mục "Trạng thái" mỗi cuối tuần | Cả nhóm | Có rồi |
| `README.md` | Giới thiệu, thành viên, trạng thái, bắt đầu nhanh (cài đặt → dữ liệu → huấn luyện → đánh giá → demo), giấy phép | TV2 (phần tái lập) | Có rồi, hoàn thiện ở T4 |
| `requirements.txt` | Thư viện chia theo nhóm. Không pin `torch` (dùng bản có sẵn trên Kaggle/Colab) | TV2 | T1 |
| `pyproject.toml` | Metadata package `viqa`, `requires-python >= 3.10`, cấu hình `ruff` (line-length 100) và `pytest` (markers `gpu`, `slow`) | TV2 | T1 |
| `.env.example` | Liệt kê biến môi trường cần có, không chứa giá trị thật | TV2 | T1 |
| `Makefile` | Lệnh tắt gọi các script với config mặc định | TV2 | T2 |
| `.github/` | `CODEOWNERS` (TV1 lead duyệt mọi PR), PR template và CI (tùy chọn) | TV2 (CODEOWNERS: TV1) | T1–T2 |

### 3.2 `configs/`

YAML cho từng thí nghiệm. Mỗi file có `exp_id` và kế thừa `base.yaml` qua khóa `base:`. Ghi đè nhanh bằng `--set`. Danh sách file ở [configs/README.md](../configs/README.md); ý nghĩa từng khóa ở doc module tương ứng. Riêng `configs/rag/subsets/test1000_qids.txt` là danh sách qid (không chứa nội dung dữ liệu) nên được commit, để mọi thí nghiệm RAG dùng chung một tập.

### 3.3 `data/`

| Thư mục | Nội dung | Commit? | Doc |
|---|---|---|---|
| `raw/` | Bản gốc tải về | Không | [modules/02](modules/02-du-lieu-va-xu-ly-tieng-viet.md) |
| `interim/` | Bản trung gian (tách từ, text trích từ PDF) | Không | modules/02 |
| `processed/` | Dữ liệu cuối theo schema ở [03](03-luong-du-lieu-va-giao-dien.md) | Không | docs/03 |
| `samples/` | Mẫu nhỏ **do nhóm tự soạn** đúng schema (≤ 50 câu hỏi, ≤ 200 đoạn) | **Có** | modules/02 |
| `manual/` | Dữ liệu nhóm gán bằng tay (câu hỏi quy chế) | **Có** | modules/02 |

### 3.4 `src/viqa/`

| Subpackage | Chức năng | Người | Doc |
|---|---|---|---|
| `common/` | Config, I/O, đường dẫn, seed, tracking, đo thời gian | TV2 | [modules/01](modules/01-ha-tang-va-tien-ich.md) |
| `text/` | Chuẩn hóa tiếng Việt, tách từ, tokenizer cho BM25 | TV2 | [modules/02](modules/02-du-lieu-va-xu-ly-tieng-viet.md) |
| `data/` | ViQuAD, kho đoạn văn và qrels, quy chế, chunking | TV1, TV2 | modules/02 |
| `qa/` | Extractive QA | TV1 | [modules/03](modules/03-extractive-qa.md) |
| `retrieval/` | BM25, dense, hybrid, reranker | TV2 | [modules/04](modules/04-retrieval.md) |
| `generation/` | LLM, prompt, hậu xử lý câu trả lời | TV3 | [modules/05](modules/05-sinh-cau-tra-loi-va-rag.md) |
| `rag/` | Pipeline RAG và retriever-reader | TV3, TV1 | modules/05 |
| `lora/` | Dữ liệu SFT, QLoRA | TV1 | [modules/06](modules/06-lora.md) |
| `evaluation/` | Metric, ảo giác, phân tích lỗi, thống kê | TV1, TV2, TV3 | [modules/07](modules/07-danh-gia-va-ket-qua.md) |

### 3.5 `scripts/`, `notebooks/`, `app/`

- `scripts/`: mỗi script đọc `--config` (cộng `--set`), in config đã resolve kèm git hash, gọi `viqa`, ghi `outputs/` và `results/`. Danh sách ở [scripts/README.md](../scripts/README.md).
- `notebooks/`: tên theo dạng `NN_tvX_mo-ta.ipynb`. Xóa output nặng trước khi commit. Xem [notebooks/README.md](../notebooks/README.md).
- `app/`: demo Gradio. Xem [modules/08](modules/08-demo-chatbot.md).

### 3.6 `results/`, `outputs/`, `reports/`, `slides/`

| Thư mục | Nội dung | Commit? | Giới hạn |
|---|---|---|---|
| `results/` | Metric JSON, bảng, hình, nhãn tay, sổ đăng ký thí nghiệm | **Có** | Dưới 5 MB mỗi file |
| `outputs/` | Checkpoint, adapter, index FAISS/BM25, prediction đầy đủ, output RAG, cache | Không | — |
| `reports/` | Source LaTeX và PDF đã nộp của proposal, milestone, final | **Có** (không commit file phụ khi biên dịch) | — |
| `slides/` | Nguồn Beamer `main.tex`, PDF slide, kịch bản demo `demo_script.md`, link video demo | **Có** (không commit file phụ khi biên dịch) | Dưới 20 MB |

### 3.7 `tests/`

| File (dự kiến) | Kiểm tra gì | Người |
|---|---|---|
| `conftest.py` | Fixture dùng chung, đặt `WANDB_MODE=disabled`. Hiện tạm thêm `src/` vào `sys.path` (TV1 tạo) cho đến khi có `pyproject.toml` | TV2 |
| `test_config.py`, `test_io.py` | Kế thừa `base:`, `--set`, đọc/ghi JSONL UTF-8 tiếng Việt | TV2 |
| `test_normalize.py`, `test_segment.py` | NFC/NFD, dấu thanh, idempotent, định dạng `_` | TV2 |
| `test_viquad.py`, `test_samples.py`, `test_corpus.py` | Không trùng title giữa train và val, `answer_start` hợp lệ, `pid` duy nhất, qrels khớp kho | TV1, TV2 |
| `test_qa_preprocess.py`, `test_phobert_align.py`, `test_qa_postprocess.py` | Nhãn span, round-trip ký tự ↔ token, n-best, ngưỡng null | TV1 |
| `test_qa_predictor.py` | API suy luận `QAPredictor` (τ, nhiều đoạn, XLM-R và PhoBERT) | TV1 |
| `test_qa_sweep.py` | Gộp kết quả sweep: sắp theo tham số (một khóa, lưới nhiều khóa, giá trị chuỗi), chọn tốt nhất theo F1 val, từ chối split test và bộ giá trị trùng | TV1 |
| `test_qa_configs.py` | Mọi `configs/qa/*.yaml` đọc được và nhất quán (giới hạn 256 của PhoBERT, `doc_stride`, τ = auto, fp16); gradient checkpointing chạy được với `SpanQAModel` | TV1 |
| `test_qa_model.py` | Shape đầu ra, mask padding, loss giảm trên batch nhỏ, khớp với `AutoModelForQuestionAnswering` (encoder tí hon, CPU) | TV1 |
| `test_qa_train.py` | Chạy `train.run` và `train.run_eval` end-to-end trên `data/samples` với encoder tí hon (XLM-R và PhoBERT), ghi đúng file kết quả | TV1 |
| `test_qa_metrics.py` | EM/F1 trên ví dụ tiếng Việt, câu không có đáp án | TV1 |
| `test_bm25.py`, `test_hybrid.py`, `test_dense.py`, `test_retrieval_metrics.py` | Điểm BM25 tính tay, RRF/weighted trên ví dụ đồ chơi, dense với encoder giả, Recall/MRR/nDCG | TV2 |
| `test_chunking.py` | Regex Chương/Điều/Khoản, độ dài chunk, tiêu đề được gắn vào chunk | TV2 |
| `test_prompts.py`, `test_generation_postprocess.py` | Định dạng prompt, tách `[i]`, nhận diện từ chối | TV3 |
| `test_rag_pipeline.py` | Mock retriever/generator, output đúng schema, chế độ oracle, chạy tiếp được sau khi ngắt | TV3 |
| `test_reader_pipeline.py` | Retriever giả + reader: schema 3.7 `mode = reader`, từ chối khi mọi đoạn null, top-k, chạy tiếp sau khi ngắt | TV1 |
| `test_lora_data.py` | Mẫu SFT đúng schema 3.8, không rò rỉ qid val/test, `[i]` khớp vị trí đoạn đúng, câu từ chối chuẩn, tất định theo seed | TV1 |
| `test_lora_train.py` | Chỉ câu trả lời assistant có nhãn (prompt = -100), mẫu quá `max_seq_len` bị bỏ chứ không cắt, template sai tiền tố thì báo lỗi, padding phải | TV1 |
| `test_lora_compare.py` | Bảng base/LoRA: delta = LoRA − base, thứ tự dòng, báo lỗi khi thiếu lần chạy hoặc khác số câu | TV1 |
| `test_rag_metrics.py`, `test_hallucination.py`, `test_stats.py` | Contain, metric từ chối, κ trên ma trận đồ chơi, bootstrap | TV3, TV2 |
| `test_refusal_metrics.py` | E4.3: ma trận từ chối, metric không xác định trả None, suy ngược 4 ô từ metric đã lưu, bảng phụ trên mẫu gán nhãn | TV3 |
| `test_auto_judge.py` | E4.2: tách đoạn ngữ cảnh, quy tắc từ chối/closed-book, chọn ngưỡng trên tập tune, đọc nhãn LLM-judge, LLM-judge với generator mock (CPU) | TV3 |
| `test_manual_grading.py` | Bảng chấm E6.2: ghép dự đoán/đáp án/ngữ cảnh, đọc ghi CSV có BOM, công thức % đúng (chặt, nới), % ảo giác, độ đúng trích nguồn, báo lỗi nhãn sai | TV1 |
| `test_error_analysis.py` | Phân loại câu hỏi theo âm tiết (không nhầm "ai" trong "hai"), biên khi chia nhóm | TV1 |
| `test_sft_data.py` | Không lọt qid của val/test, câu từ chối đúng chuẩn, chỉ số trích dẫn đúng | TV1 |
| `test_demo_backend.py` (tùy chọn) | Backend demo với retriever/reader/LLM giả, định dạng nguồn | TV3 |

Mọi test chạy trên **CPU** và không tải mô hình lớn. Test cần mô hình thật thì đánh dấu `@pytest.mark.slow` hoặc `gpu` và mặc định bị bỏ qua.

## 4. Quy tắc đặt tên

| Đối tượng | Quy tắc | Ví dụ |
|---|---|---|
| Module Python | `snake_case.py`, tiếng Anh | `phobert_align.py` |
| Config | `<mô_hình>_<biến_thể>.yaml`, chữ thường | `dense_me5_base.yaml` |
| Notebook | `NN_tvX_mo-ta.ipynb` | `20_tv2_retrieval-analysis.ipynb` |
| Thí nghiệm | `E<nhóm>.<số>` (xem [04](04-thi-nghiem-va-danh-gia.md)) | `E2.7` |
| File kết quả | `results/<module>/<exp_id>.json` | `results/retrieval/E2.7.json` |
| Thư mục output | `outputs/<module>/<exp_id>/` | `outputs/qa/E1.1/` |
| W&B run | `<exp_id>-<model>-<khóa>-s<seed>` | `E1.1-xlmrb-len384-s42` |
| Nhánh git | `tvX/<module>-<mo-ta>` | `tv1/qa-sliding-window` |
| Tag | `v0.1-tuan1`, `v0.2-tuan2`, `v0.3-milestone`, `v1.0-ban-cuoi` | |
| Tài liệu | chữ thường, không dấu, nối bằng `-` | `ke-hoach-4-tuan.md` |
| PDF nộp | `NhomXX_DeTai10.pdf` (bản cuối) | |

## 5. Được commit và không được commit

| Được commit | Không được commit |
|---|---|
| Code `src/`, `scripts/`, `app/`, `tests/` | Dữ liệu gốc hoặc dữ liệu đã xử lý của ViQuAD, PDF quy chế (để link tải trong data/README.md) |
| Config YAML, danh sách qid | Checkpoint, adapter, `*.safetensors`, `*.bin`, `*.pt`, `*.gguf` |
| `data/samples/`, `data/manual/` (file nhỏ, nhóm tự tạo) | Index `*.faiss`, embedding, prediction đầy đủ (để ở `outputs/`) |
| `results/` (dưới 5 MB mỗi file) | `wandb/`, `runs/`, `.gradio/`, cache Hugging Face |
| Source LaTeX và PDF đã nộp | File phụ của LaTeX (`*.aux`, `*.bbl`, `*.synctex.gz`...) |
| Notebook đã xóa output nặng | `.env`, `kaggle.json`, token, mật khẩu |

Trước khi commit, chạy `git status` để kiểm tra không có file lớn. Nếu lỡ commit secrets thì **thu hồi (revoke) token ngay**, rồi xóa khỏi lịch sử.

## 6. Thêm thư mục hoặc file mới

1. Kiểm tra xem đã có chỗ phù hợp trong cây ở trên chưa. Ưu tiên đặt vào module có sẵn.
2. Nếu thực sự cần chỗ mới: thêm vào cây ở mục 2 và bảng ở mục 3, thêm mô tả vào doc module, cập nhật `.gitignore` nếu nội dung lớn.
3. Thêm `.gitkeep` nếu thư mục còn rỗng. Ghi lý do trong mô tả PR.

## File TV2 bổ sung tuần 2 (26/11/2026)

- `src/viqa/data/quyche_qa.py`: kiểm tra nhãn và ánh xạ Điều/Khoản → PID.
- `src/viqa/retrieval/week2.py`, `scripts/retrieval/run_week2.py`: điều phối E2.4–E2.8, chọn cấu hình trên val.
- `scripts/report/make_tables.py`: CSV retrieval từ kết quả có thật.
- `configs/retrieval/quyche_{bm25,dense}.yaml`: index riêng cho quy chế.
- `notebooks/colab/run_retrieval_week2.ipynb`: runner GPU và xuất ZIP kết quả.
- `tests/test_quyche_qa.py`, `tests/test_retrieval_week2.py`: kiểm tra dữ liệu quy chế và chọn cấu hình.
- `results/data/quyche_{qa_validation,preparation,label_corrections}.json`: bằng chứng xử lý và nhật ký sửa nhãn nhỏ.
- `Makefile`, `.github/workflows/ci.yml`: lệnh tái lập và CI CPU.

### File bổ sung xử lý OOM / notebook v2

- `src/viqa/retrieval/checkpoints.py`: hash theo khối, kiểm tra/phục hồi dòng run cuối ghi dở.
- `tests/test_retrieval_memory.py`: OOM giả lập, nạp fp16, index/run resume và metric iterator.
- `viqa.common.io.iter_jsonl`: đọc JSONL theo dòng, giữ read_jsonl tương thích.

- `results/retrieval/week2_import_validation.json`: kiểm tra ZIP E2.4, metric, index và các thí nghiệm còn thiếu.

- `configs/retrieval/dense_best.yaml`, `hybrid_best.yaml`, `hybrid_rrf_selected.yaml`: cấu hình chốt trên val.
- `docs/tv2-week2-status.md`: trạng thái bàn giao TV2, kết quả và phần review còn lại.

- `data/manual/quyche_qa_smoke25_v1.jsonl`: snapshot tái lập smoke cũ; `quyche_qa_test.jsonl` hiện có 85 câu (v3: 60 câu TV2/TV3 + 25 câu TV1 `qc_q061`–`qc_q085`).
- `results/data/quyche_qa_source_audit.json`: fingerprint nguồn/dữ liệu, trích đoạn và PID từng câu.
- `configs/retrieval/quyche_{bm25,dense}_60.yaml`: dùng bộ 60; config smoke cũ cố định snapshot25.

## TV2 tuần 3 (working tree, không commit tự động)

- src/viqa/retrieval/ablation.py: BM25 grid NumPy và replay fusion từ cache top-100.
- src/viqa/retrieval/week3.py; scripts/retrieval/run_week3.py: điều phối E2.9/E2.10, curve và 50 lỗi.
- src/viqa/retrieval/quyche_experiments.py; scripts/retrieval/eval_quyche.py: E6.1 theo Điều, E6.3 chunking.
- src/viqa/evaluation/retrieval_analysis.py: ranking accumulator và metric theo Điều duy nhất.
- src/viqa/text/stopwords.py: 20 từ chức năng cố định của dự án.
- configs/retrieval/week3.yaml; *_week3_selected.yaml; quyche_{bge_m3,hybrid}_60.yaml: cấu hình tuần 3.
- tests/test_retrieval_ablation.py: đối chiếu công thức, cache/val guards, chunking, sample và không phân phối lại ngữ cảnh thật.
- data/manual/retrieval_error_labels_v1.json: nhãn/lý do theo 50 qid, đối chiếu nguồn bằng AI.
- results/retrieval/E2.9.json, E2.10.json, E6.1.json, E6.3.json; error_analysis_50.csv; error_analysis_summary.json; recall_curves.json.
- results/figures/recall_at_k.pdf/png; results/tables/recall_at_k.csv.
- outputs/retrieval/week3/error_analysis_50_private.csv: câu hỏi/ngữ cảnh ViQuAD thật, KHÔNG commit.
- notebooks/analysis/20_tv2_retrieval-analysis.ipynb; reports/milestone/section_retrieval_week3_draft.tex: vật liệu phân tích gửi TV1.
- docs/tv2-week3-status.md: trạng thái, lệnh tái lập và tự commit.
