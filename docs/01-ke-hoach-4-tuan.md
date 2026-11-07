# 01. Kế hoạch 4 tuần và phân công

> Kế hoạch v1 (05/11/2026). Ngày bắt đầu T1: __/__/____ (nhóm điền). Mọi thay đổi ghi vào [mục 17](#17-nhật-ký-thay-đổi-kế-hoạch).

## 0. Cách đọc

- **ID task**: `T<tuần>-<người>-<số>`, ví dụ `T1-TV1-03` (tuần 1, TV1, task 3) hoặc `T2-ALL-01` (cả nhóm). Mỗi task tương ứng **một GitHub Issue** cùng ID ([05](05-quy-trinh-lam-viec-nhom.md)).
- **N1…N7**: ngày thứ 1 đến thứ 7 của tuần. **Giờ**: số giờ ước lượng cho mỗi người làm task đó.
- **Ưu tiên**: **BB** bắt buộc · **MR** mở rộng · **TC** tùy chọn (bỏ được nếu trễ).
- **Exp ID** (E1.1, E2.4...) tra trong [04](04-thi-nghiem-va-danh-gia.md). Kết quả ghi vào [results/README.md](../results/README.md).
- Định nghĩa "xong" chung cho một task: code + test + docs cập nhật + kết quả đã ghi sổ + PR đã merge ([05 §9](05-quy-trinh-lam-viec-nhom.md#9-definition-of-done-dod-chung-cho-một-task)).

## 1. Nguyên tắc lập kế hoạch

1. **Dồn việc lên đầu.** T1 và T2 chiếm khoảng **68%** khối lượng. Cuối T2 phải xong **toàn bộ yêu cầu tối thiểu** và phần hybrid retrieval. T3–T4 chỉ còn mở rộng, phân tích, viết báo cáo và luyện tập.
2. **Có số liệu sớm.** Cuối T1 mỗi nhánh (QA, retrieval, LLM) đã có ít nhất một con số, dù chỉ là smoke test.
3. **Chốt giao diện trước, code sau.** Schema dữ liệu và giao diện module được chốt ở T1-N3 ([03](03-luong-du-lieu-va-giao-dien.md)). Mỗi người phát triển trên `data/samples` và dùng mock, không phải chờ nhau.
4. **Đóng băng kết quả theo tuần.** Cuối T2 (bản v1) và cuối T3 (bản v2). Số liệu trong báo cáo chỉ lấy từ các bản đã đóng băng.
5. **Hai tuần T5–T6 là dự phòng** theo lịch chính thức (chỉnh bản nháp, thuyết trình, vấn đáp). Vẫn commit nhỏ đều đặn vì điểm Quá trình tính cả 6 tuần.
6. **Khi trễ** thì cắt theo thứ tự **TC → MR**. Không bao giờ cắt BB.

## 2. Vai trò và trách nhiệm

| | Vai trò | Sở hữu (module, thí nghiệm) | Biên tập | Review code của | Dự phòng cho |
|---|---|---|---|---|---|
| **TV1** | QA và fine-tuning | `data/viquad`, `qa/`, `lora/`, `evaluation/qa_metrics`, `evaluation/error_analysis`, `rag/reader_pipeline` (cùng TV2) · E1, E3.8, E5 | Proposal, milestone, báo cáo cuối | TV3 | TV3 (phần LLM/RAG) |
| **TV2** | Retrieval và hạ tầng | môi trường, `common/`, `text/`, `data/{corpus,quyche,chunking}`, `retrieval/`, `evaluation/{retrieval_metrics,stats}`, `scripts/report/` · E2, E6.1, E6.3 | — | TV1 | TV1 (phần QA) |
| **TV3** | LLM, RAG và demo | `generation/`, `rag/pipeline`, `evaluation/{rag_metrics,hallucination}`, `app/`, `reports/` (thiết lập) · E3, E4, E6.2 | Slide | TV2 | TV2 (phần retrieval) |

- Phân công này khác gợi ý của đề ở một điểm: **LoRA giao cho TV1**. Lý do: sau T2 phần QA đã xong, còn TV1 đã quen fine-tune nên cân được tải T3. Báo cáo phải ghi rõ điều này.
- **TV1 là trưởng nhóm (lead):** duyệt cuối và merge mọi PR vào `main`, đồng thời duyệt mọi thay đổi kế hoạch, schema và phân công. Xem [05 §1, §3](05-quy-trinh-lam-viec-nhom.md#1-nhánh-và-quyền).
- "Review code của": người review PR cho module đó và là người **dự phòng** nếu chủ module vắng. Vì vậy reviewer phải đọc hiểu code, không chỉ bấm Approve.

## 3. Phân bổ khối lượng (giờ ước lượng)

| Tuần | TV1 | TV2 | TV3 | Cả nhóm | % tổng |
|---|---|---|---|---|---|
| **T1 (nặng)** | 19 | 19 | 18,5 | 56,5 | 34% |
| **T2 (nặng nhất)** | 18,5 | 18,5 | 18,25 | 55,25 | 34% |
| **T3 (nhẹ)** | 10 | 10 | 9,5 | 29,5 | 18% |
| **T4 (nhẹ nhất)** | 8 | 7,5 | 8 | 23,5 | 14% |
| **Tổng** | **55,5** | **55** | **54,25** | **164,75** | 100% |

Giờ GPU chạy nền (huấn luyện, encode, sinh câu trả lời) **không tính** vào bảng trên. Ngân sách GPU ở [mục 14](#14-ngân-sách-gpu).

## 4. Lịch tổng quan

Ký hiệu: ██ = trọng tâm của tuần · ░ = việc nhẹ hoặc hoàn thiện.

| Hạng mục (người) | T1 | T2 | T3 | T4 | T5–T6 |
|---|---|---|---|---|---|
| Môi trường, hạ tầng (TV2) | ██ | ░ Makefile/CI | | ░ tái lập | |
| Dữ liệu ViQuAD, split (TV1) | ██ | | | | |
| Kho đoạn văn và qrels (TV2) | ██ | | | | |
| Kho quy chế (TV3 thu thập, TV2 xử lý) | ░ thu thập | ██ | ░ đánh giá | | |
| Extractive QA (TV1) | ░ smoke | ██ | ░ ablation | | |
| BM25 tự cài (TV2) | ██ | | ░ ablation | | |
| Dense + hybrid (TV2) | | ██ | ░ ablation, reranker | | |
| LLM + prompt (TV3) | ██ smoke | ░ prompt v1 | | | |
| Pipeline RAG + đánh giá (TV3) | ░ closed-book | ██ | | | |
| Retriever + reader (TV1, TV2) | | ██ (N4) | | | |
| LoRA (TV1) | | ░ dữ liệu SFT | ██ | | |
| Ảo giác (TV3 + cả nhóm) | | ░ guideline | ██ | | |
| Demo (TV3) | | ░ v0 | ░ v1 | ░ bản cuối + video | |
| Báo cáo | ██ proposal | ░ nháp Method/Exp | ██ milestone | ██ bản cuối | ░ chỉnh, nộp |
| Slide, vấn đáp | | | ░ review chéo | ██ tập, mock | ░ ôn |

## 5. Đối chiếu với lịch 6 tuần chính thức

| Tuần chính thức | Nội dung theo đề | Sản phẩm nộp | Thời điểm nhóm làm |
|---|---|---|---|
| 1 | Đọc 2–3 bài báo, chuẩn bị dữ liệu, chạy thử môi trường | Proposal (≤ 2 trang) | T1, có thêm baseline sớm |
| 2 | Cài đặt và chạy baseline | — | T1 (smoke) và T2 (đầy đủ) |
| 3 | Cài đặt phương pháp chính | Milestone (≤ 4 trang) | Phương pháp xong ở T2; milestone viết ở T3 |
| 4 | Thí nghiệm, ablation, tinh chỉnh siêu tham số | — | T2 (sweep) và T3 (ablation) |
| 5 | Mở rộng, phân tích lỗi, trực quan hóa | Bản nháp (không chấm) | Mở rộng ở T2–T3, hình ở T4; bản nháp nộp T5 |
| 6 | Hoàn thiện báo cáo, slide, demo | Báo cáo cuối, mã nguồn, slide, thuyết trình | Xong ở T4; T6 nộp và thuyết trình |

## 6. Lịch họp chung

| Buổi | Khi nào | Thời lượng | Nội dung | Đầu ra |
|---|---|---|---|---|
| Kickoff | T1-N1 | 90 phút | Đọc đề và docs 00–02, chốt vai trò, tạo tài khoản | Issue T1 được gán, GV đã được mời |
| Sync đầu tuần | N1 hằng tuần | 30 phút | Mục tiêu tuần, lịch GPU, rủi ro | Issue của tuần được gán người |
| Sync giữa tuần | N4 hằng tuần (T2: ngày tích hợp 2–3 giờ) | 30 phút | Tiến độ, vướng mắc, đề xuất đổi giao diện | Quyết định ghi vào issue |
| Tổng kết tuần | N7 hằng tuần | 45 phút | Demo kết quả, merge PR, cập nhật docs/01, trạng thái trong CLAUDE.md và checklist ở docs/00 | Tag `v0.x` |
| Check-in không đồng bộ | Hằng ngày trong nhóm chat | 3 dòng | Hôm qua / hôm nay / vướng mắc | — |

---

## 7. Tuần 1: dựng nền, có baseline sớm, nộp proposal

**Mục tiêu:** cả 3 người chạy được môi trường (local và Kaggle/Colab); dữ liệu đã có split cố định; **mỗi nhánh có số liệu đầu tiên**; nộp proposal.

### 7.1 Tóm tắt

| ID | Người | Ngày | Giờ | Ưu tiên | Việc |
|---|---|---|---|---|---|
| T1-ALL-01 | Cả nhóm | N1 | 1,5 | BB | Kickoff |
| T1-ALL-02 | Cả nhóm | N1 | 0,5 | BB | Tài khoản, quyền, mời giảng viên |
| T1-ALL-03 | Cả nhóm | N1–N4 | 2,5 | BB | Đọc 2–3 bài chính và bài theo mảng |
| T1-ALL-04 | Cả nhóm | N3 | 0,75 | BB | Chốt giao diện v0 |
| T1-ALL-05 | Cả nhóm | N5–N6 | 2,5 | BB | Gửi nội dung proposal cho TV1, đọc lại |
| T1-ALL-06 | Cả nhóm | N7 | 0,75 | BB | Tổng kết tuần 1 |
| T1-TV1-01 | TV1 | N1–N2 | 2 | BB | Tải UIT-ViQuAD 2.0, xin bản chính thức |
| T1-TV1-02 | TV1 | N2–N3 | 2 | BB | EDA và data card |
| T1-TV1-03 | TV1 | N3 | 1 | BB | Soạn `data/samples` |
| T1-TV1-04 | TV1 | N3–N4 | 1,5 | BB | `prepare_viquad`: JSONL và split theo title |
| T1-TV1-05 | TV1 | N4–N5 | 2 | BB | Tiền xử lý XLM-R (offset, cửa sổ trượt) |
| T1-TV1-06 | TV1 | N4 | 1 | BB | Metric EM/F1 tiếng Việt |
| T1-TV1-07 | TV1 | N5–N6 | 1 | BB | Smoke fine-tune XLM-R-base (E1.0) |
| T1-TV2-01 | TV2 | N1–N2 | 2,5 | BB | Môi trường: requirements, pyproject, `.env.example`, PR template |
| T1-TV2-02 | TV2 | N2 | 1 | BB | Notebook runner cho Kaggle/Colab |
| T1-TV2-03 | TV2 | N2–N3 | 1 | BB | `common/` tối thiểu |
| T1-TV2-04 | TV2 | N3–N4 | 1,5 | BB | `text/`: chuẩn hóa, tách từ, tokenizer |
| T1-TV2-05 | TV2 | N4 | 1 | BB | Kho đoạn văn ViQuAD và qrels |
| T1-TV2-06 | TV2 | N4–N5 | 2 | BB | BM25 tự cài và đối chiếu thư viện |
| T1-TV2-07 | TV2 | N5 | 1 | BB | Metric retrieval |
| T1-TV2-08 | TV2 | N6 | 0,5 | BB | Kết quả BM25 đầu tiên (E2.1–E2.3) |
| T1-TV3-01 | TV3 | N1–N2 | 3 | BB | Smoke test LLM trên T4, chốt LLM |
| T1-TV3-02 | TV3 | N2–N3 | 1 | BB | Overleaf ACL và `reports/shared` |
| T1-TV3-03 | TV3 | N3–N4 | 1,5 | BB | Prompt v0 và `llm.py` tối thiểu |
| T1-TV3-04 | TV3 | N4–N5 | 2 | BB | Baseline closed-book trên 200 câu val (E3.1 smoke) |
| T1-TV3-05 | TV3 | N3–N5 | 1 | MR | Thu thập văn bản quy chế đào tạo |
| T1-TV1-08 | TV1 | N5–N7 | 1,5 | BB | Viết, biên tập và nộp proposal |

### 7.2 Chi tiết từng bước

#### Ngày 1: khởi động

**T1-ALL-01 · Cả nhóm · N1 · 1,5h · BB: Kickoff**
1. Cùng đọc đề bài và [00](00-tong-quan-de-tai.md), [01](01-ke-hoach-4-tuan.md), [02](02-cau-truc-thu-muc.md). Chốt vai trò TV1/TV2/TV3.
2. Điền họ tên, MSSV, GitHub vào `README.md` và `CLAUDE.md` (mục 2). Lập nhóm chat và chốt giờ họp cố định.
3. Tạo GitHub Issues cho toàn bộ task T1 (tiêu đề `[T1-TV1-01] ...`), gắn nhãn và người.
- **Đầu ra:** issue T1 đã có người nhận, lịch họp cố định.

**T1-ALL-02 · Cả nhóm · N1 · 0,5h · BB: Tài khoản và quyền**
1. Owner repo **mời giảng viên vào repo GitHub** (bắt buộc từ T1). Bật branch protection cho `main` (cần PR, 1 review và review của Code Owner, tức TV1; xem [05 §1](05-quy-trinh-lam-viec-nhom.md#1-nhánh-và-quyền)).
2. Tạo W&B team (gói academic) hoặc project public `viqa-rag`, mời giảng viên hoặc gửi link (bắt buộc chia sẻ log).
3. Mỗi người tạo tài khoản Hugging Face (token đọc/ghi), Kaggle (xác minh số điện thoại để bật GPU), Overleaf.
- **Đầu ra:** link W&B và repo ghi trong README; GV đã nhận lời mời.

**T1-TV1-01 · TV1 · N1–N2 · 2h · BB: Tải UIT-ViQuAD 2.0**
1. Gửi đơn xin bản chính thức tới nhóm UIT NLP (ghi ngày gửi vào [data/README.md](../data/README.md)).
2. Trong lúc chờ, tải bản mirror trên Hugging Face về `data/raw/viquad2/` bằng `scripts/data/download_viquad.py` (viết bản tối thiểu). Ghi id dataset, ngày tải, checksum.
3. Kiểm tra cấu trúc (kiểu SQuAD 2.0: `data → paragraphs → qas`, có `is_impossible`, `plausible_answers`), số lượng mỗi split, và test chính thức có nhãn hay không.
- **Đầu ra:** `data/raw/viquad2/` (không commit) và mục "Nguồn" trong data/README.md.
- **Phụ thuộc:** không.

**T1-TV2-01 · TV2 · N1–N2 · 2,5h · BB: Môi trường**
1. Viết `requirements.txt` theo nhóm thư viện ([modules/01](modules/01-ha-tang-va-tien-ich.md)). **Không pin `torch`**, dùng bản có sẵn trên Kaggle/Colab.
2. Viết `pyproject.toml` (package `viqa`, src-layout; cấu hình ruff và pytest), `.env.example`, `.github/pull_request_template.md`.
3. Thử `pip install -r requirements.txt && pip install -e .` trên máy local, Kaggle và Colab. Ghi phiên bản đã chạy được rồi pin lại. Kiểm tra `java -version` (VnCoreNLP cần Java).
- **Đầu ra:** cả nhóm cài được môi trường; README có mục "Cài đặt".
- **Phụ thuộc:** không.

**T1-TV3-01 · TV3 · N1–N2 · 3h · BB: Smoke test LLM trên T4**
1. Trên Kaggle/Colab T4, nạp lần lượt: `Qwen/Qwen2.5-3B-Instruct` (fp16), `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4), và một trong hai `Viet-Mistral/Vistral-7B-Chat` hoặc `SeaLLMs/SeaLLMs-v3-7B-Chat` (4-bit). Có thể thử thêm mô hình mới hơn (Qwen3, Gemma 3) nếu chạy được trên T4.
2. Đo VRAM, tốc độ (token/giây) và chất lượng trên 20 prompt tiếng Việt: 10 câu có ngữ cảnh, 5 câu không có đáp án trong ngữ cảnh (phải từ chối), 5 câu closed-book.
3. Điền bảng vào `results/rag/llm_smoke_test.md`. Chốt **LLM chính** và **LLM dự phòng**.
- **Đầu ra:** `results/rag/llm_smoke_test.md` và quyết định LLM (ghi vào [modules/05](modules/05-sinh-cau-tra-loi-va-rag.md)).
- **Phụ thuộc:** tài khoản HF (một số model yêu cầu chấp nhận license).

**T1-ALL-03 · Cả nhóm · N1–N4 · 2,5h · BB: Đọc bài báo**
1. Bài chính cả nhóm cùng đọc: UIT-ViQuAD (2020) và VLSP 2021 ViMRC (giới thiệu bản 2.0), RAG (Lewis và cộng sự, 2020), DPR (Karpukhin và cộng sự, 2020).
2. Mỗi người đọc thêm 1–2 bài trong mảng của mình ([08](08-tai-lieu-tham-khao.md)).
3. Ghi tóm tắt 3–5 dòng mỗi bài vào docs/08 và thêm BibTeX vào `reports/shared/references.bib`.
- **Đầu ra:** docs/08 có tóm tắt, `references.bib` có mục tương ứng.

#### Ngày 2–3

**T1-TV1-02 · TV1 · N2–N3 · 2h · BB: EDA và data card**
1. Notebook `notebooks/eda/01_tv1_eda-viquad.ipynb`: số bài viết, đoạn, câu hỏi theo split; tỉ lệ không có đáp án; phân phối độ dài đoạn, câu hỏi, đáp án (tính theo âm tiết, token XLM-R, token PhoBERT sau tách từ).
2. Phân loại câu hỏi theo từ để hỏi (gì / ai / khi nào / ở đâu / bao nhiêu / tại sao / như thế nào). Kiểm tra kiểu đặt dấu thanh nào chiếm đa số ("hòa" hay "hoà").
3. Tính tỉ lệ đoạn dài hơn 256 token PhoBERT và 384 token XLM-R, dùng để chọn `max_length`/`doc_stride`.
- **Đầu ra:** bảng data card điền trong [data/README.md](../data/README.md).

**T1-TV2-02 · TV2 · N2 · 1h · BB: Notebook runner Kaggle/Colab**
1. Viết `notebooks/colab/00_template_runner.ipynb` với các ô: kiểm tra GPU → clone repo (đúng branch hoặc commit) → cài đặt → nạp Secrets (HF_TOKEN, WANDB_API_KEY) → chạy script với config → tải checkpoint lên HF Hub → in và tải file kết quả JSON.
2. Cả 3 người chạy thử một script nhỏ (vd. in config) trên Kaggle.
- **Đầu ra:** runner mẫu; cả nhóm xác nhận chạy được.

**T1-TV2-03 · TV2 · N2–N3 · 1h · BB: `common/` tối thiểu**
1. `config.py` (đọc YAML, kế thừa `base:`, ghi đè `--set`), `io.py` (JSONL UTF-8), `paths.py`, `seed.py`. Viết `configs/base.yaml`.
2. Test cho config và io.
- **Đầu ra:** TV1 và TV3 import được `viqa.common`.

**T1-TV3-02 · TV3 · N2–N3 · 1h · BB: Overleaf ACL**
1. Tạo project Overleaf từ template ACL chính thức. Đặt Compiler là **XeLaTeX**, dùng `\usepackage[final]{acl}`, font Times có hỗ trợ tiếng Việt, ghi họ tên và MSSV 3 thành viên.
2. Biên dịch thử một đoạn tiếng Việt có dấu. Chép `acl.sty`, `acl_natbib.bst`, `references.bib` vào `reports/shared/`.
- **Đầu ra:** Overleaf biên dịch được; link Overleaf gửi cả nhóm.

**T1-ALL-04 · Cả nhóm · N3 · 0,75h · BB: Chốt giao diện v0**
1. Rà và chốt [03](03-luong-du-lieu-va-giao-dien.md): schema JSONL, quy ước ID (`qid`, `pid`), định dạng retrieval run, output RAG, file kết quả, tên `exp_id`.
2. TV1 đẩy `data/samples/` (T1-TV1-03) để TV2 và TV3 phát triển mà không cần dữ liệu đầy đủ.
- **Đầu ra:** docs/03 ở trạng thái "v0 đã chốt"; từ đây mọi thay đổi phải qua PR nhãn `interface-change`.

**T1-TV1-03 · TV1 · N3 · 1h · BB: Soạn `data/samples`**
1. Lấy 8–10 đoạn Wikipedia tiếng Việt (CC BY-SA, ghi nguồn). Tự đặt 30–50 câu hỏi theo đúng schema, khoảng 10 câu không có đáp án.
2. TV2 bổ sung khoảng 100–200 đoạn nhiễu cho `corpus_sample.jsonl` và tạo `qrels_sample.jsonl`.
- **Đầu ra:** `data/samples/{viquad_sample,corpus_sample,qrels_sample}.jsonl` (có commit).

**T1-TV2-04 · TV2 · N3–N4 · 1,5h · BB: `text/`**
1. `normalize.py`: `normalize_unicode` (NFC, khoảng trắng, ký tự ẩn), `normalize_tone` (thống nhất vị trí dấu thanh), `normalize_for_match` (thêm lowercase, bỏ dấu câu).
2. `segment.py`: bao các backend `vncorenlp` (cho PhoBERT), `pyvi`, `underthesea`, có cache. `tokenize.py`: tách token cho BM25 theo âm tiết hoặc theo từ, tùy chọn bỏ stopword.
3. Test: NFC/NFD, các cặp dấu thanh, idempotent (chuẩn hóa hai lần vẫn ra cùng kết quả).
- **Đầu ra:** `viqa.text` dùng chung cho QA, retrieval và metric.

**T1-TV3-05 · TV3 · N3–N5 · 1h · MR: Thu thập quy chế đào tạo**
1. Tải văn bản quy chế đào tạo đại học của trường (ưu tiên PDF có lớp text hoặc DOCX, tránh bản scan), có thể thêm quy định liên quan (học vụ, tốt nghiệp...).
2. Lưu vào `data/raw/quyche/` và ghi nguồn (link, số hiệu, ngày ban hành) vào data/README.md.
- **Đầu ra:** 1–3 văn bản quy chế cùng nguồn.

#### Ngày 3–5

**T1-TV1-04 · TV1 · N3–N4 · 1,5h · BB: `prepare_viquad`**
1. `data/viquad.py`: làm phẳng JSON thành bản ghi (một câu hỏi mỗi dòng); chuẩn hóa NFC; **tính lại `answer_start`** sau chuẩn hóa và kiểm tra `context[start:start+len] == text`.
2. Gán `doc_id`/`pid` theo quy ước ở docs/03. Tách **val khoảng 10% từ train theo title** (seed 42). Test là dev chính thức.
3. Script `prepare_viquad.py` ghi `data/processed/viquad/{train,val,test}.jsonl`, kèm test kiểm tra không có title nào nằm ở cả train và val.
- **Đầu ra:** split cố định (ghi phiên bản v0 vào data/README.md).
- **Phụ thuộc:** T1-TV1-01.

**T1-TV1-06 · TV1 · N4 · 1h · BB: Metric EM/F1**
1. `evaluation/qa_metrics.py`: chuẩn hóa bằng `normalize_for_match`, EM, F1 theo âm tiết, gộp theo tổng/HasAns/NoAns, tìm ngưỡng null tốt nhất.
2. Test với các ví dụ tiếng Việt (dấu câu, hoa thường, dấu thanh, câu không có đáp án). TV2 review.
- **Đầu ra:** metric dùng chung (TV3 dùng lại cho RAG).
- **Phụ thuộc:** T1-TV2-04.

**T1-TV2-05 · TV2 · N4 · 1h · BB: Kho đoạn văn và qrels**
1. `data/corpus.py` và `scripts/data/build_corpus.py`: gom các đoạn duy nhất từ mọi split thành `data/processed/corpus/viquad_corpus.jsonl`, và tạo `data/processed/qrels/viquad_{val,test}.jsonl`.
2. Test: `pid` là duy nhất, mọi `pid` trong qrels đều có trong kho.
- **Đầu ra:** kho đoạn văn và qrels.
- **Phụ thuộc:** T1-TV1-04 (trước đó phát triển trên `data/samples`).

**T1-TV2-06 · TV2 · N4–N5 · 2h · BB: BM25 tự cài**
1. `retrieval/base.py` (giao diện `Retriever`, `Hit`) và `retrieval/bm25.py`: inverted index, IDF kiểu Lucene, tham số k1=1,5, b=0,75, `search`/`batch_search`, `save`/`load`.
2. Đối chiếu với `bm25s` (method `lucene`) trên tập nhỏ: top-10 phải trùng và điểm lệch dưới 1e-4.
3. Test với kho đồ chơi có điểm tính tay.
- **Đầu ra:** BM25 chạy được trên kho ViQuAD.
- **Phụ thuộc:** T1-TV2-04.

**T1-TV1-05 · TV1 · N4–N5 · 2h · BB: Tiền xử lý XLM-R**
1. `qa/preprocess.py`: tokenize cặp (câu hỏi, ngữ cảnh) với `truncation="only_second"`, `max_length=384`, `stride=128`, `return_offsets_mapping`. Gán nhãn start/end, và gán CLS nếu không có đáp án hoặc đáp án không nằm trọn trong cửa sổ.
2. Test round-trip: từ nhãn token suy ngược ra ký tự phải lấy lại đúng đáp án.
- **Đầu ra:** feature sẵn sàng để huấn luyện.
- **Phụ thuộc:** T1-TV1-04.

**T1-TV2-07 · TV2 · N5 · 1h · BB: Metric retrieval**
1. `evaluation/retrieval_metrics.py`: Recall@k, MRR@10, nDCG@10, answer-recall@k, thống kê độ trễ.
2. Test trên run đồ chơi.
- **Đầu ra:** `scripts/retrieval/eval_retrieval.py` tối thiểu.

**T1-TV3-03 · TV3 · N3–N4 · 1,5h · BB: Prompt v0 và `llm.py`**
1. `generation/prompts.py`: template v0 cho RAG (đoạn đánh số [1..k], trả lời ngắn, câu từ chối chuẩn) và closed-book.
2. `generation/llm.py` tối thiểu: nạp model fp16 hoặc 4-bit, chat template, sinh theo batch bằng greedy, padding trái.
- **Đầu ra:** sinh được câu trả lời cho một lô câu hỏi.
- **Phụ thuộc:** T1-TV3-01.

**T1-TV3-04 · TV3 · N4–N5 · 2h · BB: Closed-book 200 câu val (E3.1 smoke)**
1. Lấy 200 câu ngẫu nhiên từ val (seed 42), giữ tỉ lệ có/không đáp án. Chạy closed-book với LLM chính.
2. Tính EM/F1 (dùng `qa_metrics`), Contain và tỉ lệ từ chối. Ghi nhận xét về độ dài và kiểu câu trả lời.
- **Đầu ra:** `results/rag/E3.1.json` (bản smoke) và vài ví dụ cho proposal.
- **Phụ thuộc:** T1-TV1-04, T1-TV1-06, T1-TV3-03.

**T1-TV1-07 · TV1 · N5–N6 · 1h (+ GPU) · BB: Smoke fine-tune XLM-R-base (E1.0)**
1. `qa/model.py` (encoder + span head + loss) và `qa/train.py` bản tối thiểu. Chạy 20% train trong 1 epoch trên Kaggle, log W&B.
2. Đánh giá trên val với hậu xử lý đơn giản (ngưỡng null 0).
- **Đầu ra:** `results/qa/E1.0.json` và một dòng trong sổ thí nghiệm.
- **Phụ thuộc:** T1-TV1-05, T1-TV1-06, T1-TV2-02.

**T1-TV2-08 · TV2 · N6 · 0,5h · BB: Kết quả BM25 đầu tiên (E2.1–E2.3)**
1. Chạy BM25 với token âm tiết (E2.1), token từ (E2.2) và bản thư viện để đối chiếu (E2.3) trên val và test.
- **Đầu ra:** `results/retrieval/E2.1–E2.3.json`.
- **Phụ thuộc:** T1-TV2-05, T1-TV2-06, T1-TV2-07.

#### Ngày 5–7: proposal

**T1-ALL-05 · Cả nhóm · N5–N6 · 2,5h · BB: Nội dung proposal (≤ 2 trang)**
1. TV1 viết toàn bộ proposal. TV2 gửi TV1 nội dung retrieval và cách đánh giá; TV3 gửi nội dung LLM/RAG, ảo giác và kết quả smoke test LLM. Mỗi người đọc lại phần kỹ thuật của mình.
2. Chèn số liệu sơ bộ nếu đã có (E1.0, E2.1, E3.1). Mỗi người đọc chéo phần của người khác trước hết ngày N6 (hạn nội bộ).
- **Đầu ra:** bản thảo proposal trên Overleaf. Dàn ý ở [06](06-bao-cao-acl-va-thuyet-trinh.md).

**T1-TV1-08 · TV1 · N5–N7 · 1,5h · BB: Viết, biên tập và nộp proposal**
1. Ghép bài, kiểm tra giới hạn 2 trang, chế độ final, trích dẫn. Xuất PDF, nộp, rồi commit source và PDF vào `reports/proposal/`.
- **Đầu ra:** proposal đã nộp đúng hạn.

**T1-ALL-06 · Cả nhóm · N7 · 0,75h · BB: Tổng kết tuần 1**
1. Demo kết quả đầu tiên, merge PR, cập nhật trạng thái trong `CLAUDE.md` và checklist ở docs/00. Tag `v0.1-tuan1`.
2. Tạo issue cho T2 và rà rủi ro (mục 13).

### 7.3 Definition of Done tuần 1

- [ ] Giảng viên đã được mời vào GitHub và W&B.
- [ ] Cả 3 người chạy được `pytest` local và runner trên Kaggle/Colab.
- [ ] Split v0 cố định và data card đã điền.
- [ ] Có số đầu tiên: E1.0 (QA), E2.1–E2.3 (BM25), E3.1 smoke (closed-book).
- [ ] Proposal đã nộp. Schema v0 đã chốt.

---

## 8. Tuần 2: phương pháp chính và RAG end-to-end (tuần nặng nhất)

**Mục tiêu:** xong **toàn bộ yêu cầu tối thiểu** cùng hybrid retrieval. Có số liệu closed-book, RAG (BM25 / dense / hybrid), oracle và reader. Demo v0 chạy được. Dữ liệu cho LoRA và guideline ảo giác đã sẵn sàng.

### 8.1 Tóm tắt

| ID | Người | Ngày | Giờ | Ưu tiên | Việc |
|---|---|---|---|---|---|
| T2-ALL-01 | Cả nhóm | N1 | 0,5 | BB | Họp đầu tuần, chia lịch GPU |
| T2-ALL-02 | Cả nhóm | cả tuần | 1 | BB | Review PR theo vòng |
| T2-ALL-03 | Cả nhóm | N4 | 2,5 | BB | Ngày tích hợp, pipeline retriever + reader (E3.8) |
| T2-ALL-04 | Cả nhóm | N5–N7 | 1 | MR | Mỗi người soạn 20–30 câu hỏi quy chế |
| T2-ALL-05 | Cả nhóm | N6–N7 | 2 | BB | Đóng băng kết quả v1, nháp Method/Experiments |
| T2-ALL-06 | Cả nhóm | N7 | 0,75 | BB | Tổng kết tuần 2 |
| T2-TV1-01 | TV1 | N1–N2 | 2 | BB | Fine-tune XLM-R-base đầy đủ (E1.1) |
| T2-TV1-02 | TV1 | N2 | 1,5 | BB | Hậu xử lý n-best và ngưỡng null |
| T2-TV1-03 | TV1 | N2–N3 | 3 | BB | Căn chỉnh span cho PhoBERT |
| T2-TV1-04 | TV1 | N3 | 0,75 | BB | `predictor.py` và checkpoint lên HF Hub |
| T2-TV1-05 | TV1 | N3–N4 | 1 | BB | Fine-tune PhoBERT-base (E1.2) |
| T2-TV1-06 | TV1 | N5–N6 | 1,5 | MR | XLM-R-large (E1.3) hoặc PhoBERT-large (E1.4); sweep lr (E1.7) |
| T2-TV1-07 | TV1 | N6 | 1 | MR | Dữ liệu SFT cho LoRA |
| T2-TV2-01 | TV2 | N1–N2 | 3 | BB | Dense retrieval với 3 encoder (E2.4–E2.6) |
| T2-TV2-02 | TV2 | N2–N3 | 1 | BB | Đánh giá dense và độ trễ |
| T2-TV2-03 | TV2 | N3 | 0,75 | BB | `factory.py`: tạo retriever từ config |
| T2-TV2-04 | TV2 | N4–N5 | 2 | MR | Hybrid RRF và weighted (E2.7–E2.8) |
| T2-TV2-05 | TV2 | N5–N6 | 3 | MR | Kho quy chế: parse, chunk, index |
| T2-TV2-06 | TV2 | N6–N7 | 0,5 | MR | Gom và kiểm tra bộ câu hỏi quy chế |
| T2-TV2-07 | TV2 | N6 | 0,5 | TC | Makefile (và CI nếu kịp) |
| T2-TV3-01 | TV3 | N1–N3 | 3,5 | BB | Pipeline RAG v1 |
| T2-TV3-02 | TV3 | N2 | 1 | BB | Prompt v1 (few-shot, định dạng trích dẫn) |
| T2-TV3-03 | TV3 | N3 | 1 | BB | `run_rag`, `eval_rag`, `rag_metrics`, tập con test1000 |
| T2-TV3-04 | TV3 | N5–N6 | 2 | BB | Ma trận RAG v1 (E3.1–E3.6) |
| T2-TV3-05 | TV3 | N5 | 1 | MR | Guideline gán nhãn ảo giác, `sample_for_annotation` |
| T2-TV3-06 | TV3 | N6–N7 | 2 | MR | Demo v0 |

### 8.2 Chi tiết từng bước

#### Ngày 1–3

**T2-ALL-01 · Cả nhóm · N1 · 0,5h · BB: Họp đầu tuần**
1. Chốt mục tiêu tuần (DoD mục 8.3). Lập **lịch GPU**: tài khoản Kaggle nào chạy job nào, ước lượng giờ (mục 14).

**T2-TV1-01 · TV1 · N1–N2 · 2h (+ GPU) · BB: XLM-R-base đầy đủ (E1.1)**
1. Viết `configs/qa/xlmr_base.yaml` (lr 3e-5, 3 epoch, batch 16, fp16, warmup 10%). Chạy bằng chế độ "Save & Run All" của Kaggle để job chạy nền.
2. Đánh giá trên val sau mỗi epoch và giữ checkpoint có F1 val tốt nhất.
- **Đầu ra:** checkpoint E1.1 trong `outputs/qa/E1.1/` và run W&B.

**T2-TV1-02 · TV1 · N2 · 1,5h · BB: Hậu xử lý n-best và ngưỡng null**
1. `qa/postprocess.py`: gom feature theo example, lấy top-20 start/end, lọc span hợp lệ (nằm trong ngữ cảnh, độ dài ≤ `max_answer_tokens`), null score = min qua các feature.
2. Tune ngưỡng τ trên val (`best_f1_thresh`), rồi áp dụng τ đó cho test. Ghi τ vào file kết quả.
- **Đầu ra:** `results/qa/E1.1.json` (EM/F1 tổng, HasAns, NoAns trên test).

**T2-TV1-03 · TV1 · N2–N3 · 3h · BB: Căn chỉnh span cho PhoBERT**
1. `qa/phobert_align.py`: tách từ bằng RDRSegmenter, ánh xạ từ ↔ ký tự trên ngữ cảnh gốc, ánh xạ từ ↔ subword. Cửa sổ trượt trong giới hạn 256 token ([modules/03 §5](modules/03-extractive-qa.md)).
2. Test round-trip trên `data/samples` và 1.000 mẫu train: ít nhất 99% đáp án khôi phục đúng. Đếm số ca lệch biên.
- **Đầu ra:** feature PhoBERT sẵn sàng; thống kê lệch biên ghi vào data card.

**T2-TV2-01 · TV2 · N1–N2 · 3h (+ GPU) · BB: Dense retrieval (E2.4–E2.6)**
1. `retrieval/dense.py`: bao encoder (`intfloat/multilingual-e5-base` với tiền tố `query:`/`passage:`, `BAAI/bge-m3`, `bkai-foundation-models/vietnamese-bi-encoder` với input đã tách từ), chuẩn hóa vector, dùng FAISS `IndexFlatIP`.
2. `scripts/retrieval/build_index.py`: encode kho trên GPU, lưu index, danh sách `pid` và metadata.
- **Đầu ra:** 3 index trong `outputs/retrieval/`.

**T2-TV2-02 · TV2 · N2–N3 · 1h · BB: Đánh giá dense**
1. Chạy `eval_retrieval` cho E2.4–E2.6 trên val và test. Đo độ trễ encode câu hỏi và tìm kiếm (median, p95), ghi rõ CPU hay GPU.
- **Đầu ra:** `results/retrieval/E2.4–E2.6.json`.

**T2-TV3-01 · TV3 · N1–N3 · 3,5h · BB: Pipeline RAG v1**
1. `generation/postprocess.py`: tách câu trả lời, trích `[i]` thành `pid`, nhận diện câu từ chối, xóa phần mô hình lặp lại prompt.
2. `rag/pipeline.py`: ba chế độ `closed_book` / `rag` / `oracle`. Chạy theo lô, ghi dần (append) và **chạy tiếp được nếu bị ngắt**. Output đúng schema ở docs/03 §3.7.
3. Test với mock retriever và mock generator.
- **Đầu ra:** pipeline chạy end-to-end với BM25 (của TV2) trên `data/samples`.

**T2-TV3-02 · TV3 · N2 · 1h · BB: Prompt v1**
1. Thêm 2 ví dụ few-shot (một có đáp án kèm trích dẫn, một từ chối), chuẩn hóa định dạng `[i]`. Chỉ thử trên **50 câu val**, không dùng test.
- **Đầu ra:** `prompt_version = v1` được chốt và ghi vào modules/05.

**T2-TV1-04 · TV1 · N3 · 0,75h · BB: `predictor.py` và HF Hub**
1. `qa/predictor.py`: `predict(question, context)` và `predict_over_passages(question, passages)` (dùng cho reader pipeline và demo). Hỗ trợ cả XLM-R và PhoBERT.
2. Đẩy checkpoint E1.1 lên HF Hub (repo private) và ghi link vào `results/README.md`.
- **Đầu ra:** API reader sẵn sàng cho ngày tích hợp.

**T2-TV2-03 · TV2 · N3 · 0,75h · BB: `factory.py`**
1. `build_retriever(cfg)` trả về BM25, dense hoặc hybrid đã nạp sẵn index. TV3 và demo chỉ dùng hàm này.
- **Đầu ra:** giao diện ổn định cho `rag/` và `app/`.

**T2-TV3-03 · TV3 · N3 · 1h · BB: Script đánh giá RAG**
1. `scripts/rag/run_rag.py`, `scripts/rag/eval_rag.py`, `evaluation/rag_metrics.py` (EM/F1/Contain trên câu có đáp án; precision/recall của từ chối; độ chính xác trích nguồn; độ trễ).
2. Tạo `configs/rag/subsets/test1000_qids.txt`: 1.000 qid lấy từ test (seed 42), giữ tỉ lệ có/không đáp án. Commit file này để mọi điều kiện dùng chung một tập.
- **Đầu ra:** đánh giá được một file output RAG.

**T2-TV1-05 · TV1 · N3–N4 · 1h (+ GPU) · BB: PhoBERT-base (E1.2)**
1. `configs/qa/phobert_base.yaml` (`vinai/phobert-base-v2`, max_length 256, stride 128). Huấn luyện, tune τ trên val, đánh giá test.
- **Đầu ra:** `results/qa/E1.2.json`.

#### Ngày 4: tích hợp

**T2-ALL-03 · Cả nhóm · N4 · 2,5h · BB: Ngày tích hợp**
1. Nối `build_retriever` (BM25 và dense tốt nhất) vào `RAGPipeline`. Chạy end-to-end trên `data/samples`, rồi trên 50 câu val.
2. TV1 và TV2 dựng `rag/reader_pipeline.py` (retriever → `predict_over_passages`) và chạy E3.8 trên test1000.
3. Sửa các chỗ lệch giao diện. Mọi thay đổi schema đều cập nhật vào docs/03.
- **Đầu ra:** test end-to-end chạy xanh; `results/rag/E3.8.json`.

#### Ngày 4–6

**T2-TV2-04 · TV2 · N4–N5 · 2h · MR: Hybrid (E2.7–E2.8)**
1. `retrieval/hybrid.py`: lấy top-100 ứng viên từ mỗi retriever. RRF với k=60; weighted dùng chuẩn hóa min-max theo từng câu hỏi với α ∈ {0,3; 0,5; 0,7}.
2. Chọn cấu hình tốt nhất **trên val**, rồi báo cáo trên test.
- **Đầu ra:** `results/retrieval/E2.7–E2.8.json`, các file `configs/retrieval/hybrid_*.yaml`.

**T2-TV3-05 · TV3 · N5 · 1h · MR: Guideline ảo giác**
1. Viết `results/hallucination/guideline.md`: định nghĩa 6 nhãn kèm ví dụ tiếng Việt, quy trình gán ([04 §8](04-thi-nghiem-va-danh-gia.md#8-giao-thức-đánh-giá-ảo-giác)).
2. `scripts/rag/sample_for_annotation.py`: chọn 60 qid (40 có đáp án, 20 không), tạo batch gán nhãn **ẩn điều kiện** và file khóa.
- **Đầu ra:** guideline và script sẵn sàng cho T3.

**T2-TV2-05 · TV2 · N5–N6 · 3h · MR: Kho quy chế**
1. `data/quyche.py`: trích text từ PDF/DOCX, làm sạch (header, footer, số trang, ngắt dòng), chuẩn hóa NFC, nhận diện cấu trúc Chương → Điều → Khoản → Điểm.
2. `data/chunking.py`: mỗi Điều là một chunk nếu ≤ 300 từ, dài hơn thì tách theo Khoản và gắn tiêu đề "Điều X. ..." vào từng chunk. Test regex trên đoạn mẫu.
3. Build BM25 và dense index cho `quyche_corpus.jsonl`.
- **Đầu ra:** kho quy chế đã được đánh index.

**T2-TV3-04 · TV3 · N5–N6 · 2h (+ GPU) · BB: Ma trận RAG v1 (E3.1–E3.6)**
1. Trên test1000 với LLM chính: closed-book (E3.1), BM25 (E3.2), dense tốt nhất (E3.3), hybrid tốt nhất (E3.4), oracle (E3.5), top-k ∈ {1, 3, 5} (E3.6).
2. Chạy `eval_rag` cho tất cả. Ghi các ví dụ tốt và xấu để dùng cho phần phân tích.
- **Đầu ra:** `results/rag/E3.1–E3.6.json`.

**T2-TV1-06 · TV1 · N5–N6 · 1,5h (+ GPU) · MR: Mô hình large và sweep lr**
1. XLM-R-large (E1.3): fp16, batch 4 × gradient accumulation 8, gradient checkpointing, lr 1,5e-5. Nếu hết quota GPU thì thay bằng PhoBERT-large (E1.4).
2. Sweep lr {2e-5, 3e-5, 5e-5} trên base với 1 epoch (E1.7), chỉ đánh giá trên val.
- **Đầu ra:** `results/qa/E1.3.json` (hoặc E1.4) và `results/qa/E1.7.json`.

**T2-TV1-07 · TV1 · N6 · 1h · MR: Dữ liệu SFT cho LoRA**
1. `lora/data.py` và `scripts/lora/build_sft_data.py`: chỉ lấy từ **train**. Prompt giống prompts v1, gồm đoạn đúng và 2–4 đoạn nhiễu lấy bằng BM25, xáo thứ tự. Câu trả lời mẫu là đáp án kèm `[i]`, hoặc câu từ chối. Lấy 5–10 nghìn mẫu.
2. Test: không có qid nào của val/test lọt vào; chỉ số trích dẫn khớp vị trí đoạn đúng.
- **Đầu ra:** `data/processed/sft/{train,val}.jsonl`.

**T2-TV3-06 · TV3 · N6–N7 · 2h · MR: Demo v0**
1. `app/app.py` và `app/backend.py`: tab Extractive QA (dùng `predictor`) và tab Chatbot RAG (BM25 hoặc hybrid với LLM chính). Hiển thị nguồn.
2. Chạy thử trên Colab với `share=True`.
- **Đầu ra:** demo v0 chạy được.

**T2-ALL-04 · Cả nhóm · N5–N7 · 1h · MR: Soạn câu hỏi quy chế**
1. Mỗi người soạn 20–30 câu hỏi về quy chế (khoảng 15% là câu không có trong quy chế), ghi `answer`, `article_refs`, `type`, `author` vào `data/manual/quyche_qa_test.jsonl`.

**T2-TV2-06 · TV2 · N6–N7 · 0,5h · MR: Gom bộ câu hỏi quy chế**
1. Kiểm tra trùng lặp và định dạng, ánh xạ `article_refs` sang `gold_pids`, sinh `data/processed/qrels/quyche_test.jsonl`.

**T2-TV2-07 · TV2 · N6 · 0,5h · TC: Makefile (và CI)**
1. Thêm `Makefile` với các target `setup`, `lint`, `test`, `data`, `index`, `eval-retrieval`, `rag`, `tables`, `demo`. Nếu kịp thì thêm `.github/workflows/ci.yml` chạy ruff và pytest trên CPU.

#### Ngày 6–7: đóng băng kết quả v1

**T2-ALL-02 · Cả nhóm · cả tuần · 1h · BB: Review PR**
1. Review theo vòng: TV2 review TV1, TV3 review TV2, TV1 review TV3. Reviewer chạy lại test và đặt ít nhất một câu hỏi về code. Sau đó TV1 (lead) duyệt cuối và merge.

**T2-ALL-05 · Cả nhóm · N6–N7 · 2h · BB: Đóng băng kết quả v1**
1. Cập nhật sổ thí nghiệm. Lập bảng QA, retrieval và RAG v1 (lúc này có thể điền tay từ file JSON; tự động hóa ở T4).
2. Mỗi người viết nháp phần Method và Experiments của mình trên Overleaf (dùng cho milestone và báo cáo cuối).

**T2-ALL-06 · Cả nhóm · N7 · 0,75h · BB: Tổng kết tuần 2**
1. Demo pipeline đầy đủ, merge PR, tag `v0.2-tuan2`, cập nhật trạng thái. Tạo issue cho T3.

### 8.3 Definition of Done tuần 2

- [ ] **Yêu cầu tối thiểu xong:** XLM-R và PhoBERT có EM/F1 trên test (E1.1, E1.2). RAG có BM25, dense và một LLM mở, trả lời kèm nguồn (E3.2, E3.3).
- [ ] Hybrid xong (E2.7, E2.8). Có số closed-book, oracle và reader (E3.1, E3.5, E3.8).
- [ ] Checkpoint QA đã lên HF Hub. Index đã lưu. Demo v0 chạy được.
- [ ] Dữ liệu SFT, guideline ảo giác và bộ câu hỏi quy chế đã sẵn sàng.
- [ ] Nháp Method và Experiments đã có trên Overleaf.

---

## 9. Tuần 3: mở rộng có trọng tâm và nộp milestone

**Mục tiêu:** có kết quả LoRA, bảng ảo giác có κ, ablation và phân tích lỗi; demo v1; nộp milestone.

### 9.1 Tóm tắt

| ID | Người | Ngày | Giờ | Ưu tiên | Việc |
|---|---|---|---|---|---|
| T3-ALL-01 | Cả nhóm | N1–N5 | 2 | MR | Gán nhãn ảo giác (khoảng 93 mẫu mỗi người) |
| T3-ALL-02 | Cả nhóm | N5–N6 | 2 | BB | Gửi nội dung và số liệu milestone cho TV1, đọc lại |
| T3-ALL-03 | Cả nhóm | N6 | 1 | BB | Review chéo lần 1: trình bày module |
| T3-ALL-04 | Cả nhóm | N7 | 0,5 | BB | Tổng kết tuần 3, tag |
| T3-TV1-01 | TV1 | N1–N3 | 2,5 | MR | QLoRA Qwen2.5-1.5B-Instruct (E5.1) |
| T3-TV1-02 | TV1 | N3–N4 | 1 | MR | So sánh base với LoRA |
| T3-TV1-03 | TV1 | N2–N4 | 1 | MR | Ablation QA (E1.5, E1.6) và phân tích lỗi QA |
| T3-TV2-01 | TV2 | N1–N2 | 1,5 | MR | Ablation retrieval (E2.9, E2.10), đường cong Recall@k |
| T3-TV2-02 | TV2 | N2–N3 | 1 | MR | Phân tích 50 lỗi truy hồi |
| T3-TV2-03 | TV2 | N3–N4 | 1 | MR | Đánh giá kho quy chế (E6.1); E6.3 và reranker E2.11 nếu kịp |
| T3-TV1-04 | TV1 | N5–N7 | 1 | BB | Viết, biên tập và nộp milestone |
| T3-TV3-01 | TV3 | N1 | 0,5 | MR | Lấy mẫu và tạo batch gán nhãn |
| T3-TV3-02 | TV3 | N3–N5 | 1,5 | MR | Bộ chấm tự động, κ, bảng ảo giác (E4.1–E4.3) |
| T3-TV3-03 | TV3 | N2–N4 | 2 | MR | Demo v1 và RAG trên quy chế (E6.2) |

### 9.2 Chi tiết từng bước

**T3-TV3-01 · TV3 · N1 · 0,5h · MR: Tạo batch gán nhãn**
1. Chạy `sample_for_annotation` cho đợt 1 (closed-book E3.1 và RAG-hybrid E3.4). Đợt 2 (LoRA E5.1) chạy khi có output của TV1.
2. Chia việc: 50 mẫu chung cho cả 3 người, phần còn lại chia đều. Tổng cộng 180 mẫu, mỗi người khoảng 93 mẫu.

**T3-ALL-01 · Cả nhóm · N1–N5 · 2h · MR: Gán nhãn ảo giác**
1. Đọc guideline, gán thử 10 mẫu chung, rồi họp 15 phút để thống nhất cách hiểu nhãn.
2. Gán phần còn lại vào CSV của mình (không xem điều kiện sinh ra câu trả lời): đợt 1 ở N1–N3, đợt 2 ở N4–N5.
- **Đầu ra:** `results/hallucination/annotations/*_tv{1,2,3}.csv`.

**T3-TV1-01 · TV1 · N1–N3 · 2,5h (+ GPU) · MR: QLoRA (E5.1)**
1. `lora/train.py` và `configs/lora/qwen2.5-1.5b_qlora.yaml`: NF4 4-bit, compute fp16, r=16, α=32, dropout 0,05, các module attention và MLP, lr 2e-4, 1–2 epoch, max_seq_len 1024, chỉ tính loss trên phần trả lời.
2. Chạy trên Kaggle ở chế độ nền, log W&B, đẩy adapter lên HF Hub (private).
- **Đầu ra:** adapter E5.1.

**T3-TV1-02 · TV1 · N3–N4 · 1h (+ GPU) · MR: Base so với LoRA**
1. Dùng `run_rag` với `generator.adapter` trên test1000 ở hai chế độ oracle và hybrid. So sánh với base 1.5B và LLM chính: EM/F1, Contain, từ chối đúng, trích nguồn.
2. Gửi output cho TV3 để đưa vào đợt gán nhãn 2.
- **Đầu ra:** `results/lora/E5.1.json`.

**T3-TV1-03 · TV1 · N2–N4 · 1h · MR: Ablation và phân tích lỗi QA**
1. E1.5: max_length/doc_stride ∈ {256, 384, 512} × {64, 128} trên base, 1 epoch, đánh giá val. E1.6: PhoBERT có và không tách từ.
2. `evaluation/error_analysis.py` cùng notebook `10_tv1_qa-error-analysis`: F1 theo loại câu hỏi, độ dài đáp án, độ dài ngữ cảnh; bảng nhầm lẫn HasAns/NoAns; 10 ví dụ lỗi tiêu biểu.
- **Đầu ra:** `results/qa/E1.5.json`, `E1.6.json` và hình trong `results/figures/`.

**T3-TV2-01 · TV2 · N1–N2 · 1,5h · MR: Ablation retrieval**
1. E2.9: BM25 với có/không stopword, k1 ∈ {0,9; 1,2; 1,5; 2,0}, b ∈ {0,5; 0,75; 0,9}. E2.10: RRF-k ∈ {10, 30, 60, 100}, α, số ứng viên. Chỉ đánh giá trên val.
2. Vẽ đường cong Recall@k (k từ 1 đến 100) cho BM25, dense tốt nhất và hybrid.
- **Đầu ra:** `results/retrieval/E2.9.json`, `E2.10.json`, `results/figures/recall_at_k.pdf`.

**T3-TV2-02 · TV2 · N2–N3 · 1h · MR: Phân tích lỗi truy hồi**
1. Lấy 50 câu mà hybrid trượt top-10. Phân loại lỗi: lệch từ vựng/diễn đạt lại, thực thể/số liệu, đoạn gần trùng có chứa đáp án, câu hỏi mơ hồ, lỗi tách từ.
- **Đầu ra:** bảng phân loại lỗi và ví dụ trong notebook `20_tv2_retrieval-analysis`.

**T3-TV2-03 · TV2 · N3–N4 · 1h · MR: Đánh giá trên kho quy chế**
1. E6.1: Recall@k theo Điều trên `quyche_test`. Nếu kịp: E6.3 (so sánh các cách chia chunk) và E2.11 (reranker `BAAI/bge-reranker-v2-m3` trên top-20).
- **Đầu ra:** `results/retrieval/E6.1.json` (và E6.3, E2.11 nếu làm).

**T3-TV3-03 · TV3 · N2–N4 · 2h · MR: Demo v1 và RAG trên quy chế (E6.2)**
1. Demo v1: chọn kho (ViQuAD / quy chế), retriever, top-k, bộ sinh (LLM / LLM+LoRA / reader); hiển thị nguồn kèm đoạn trích; hiển thị độ trễ; có câu hỏi mẫu.
2. E6.2: chạy RAG trên `quyche_test`, chấm tay độ đúng và ảo giác (2 người chấm mỗi câu).
- **Đầu ra:** demo v1, `results/rag/E6.2.json`.

**T3-TV3-02 · TV3 · N3–N5 · 1,5h (+ GPU) · MR: Bộ chấm tự động và κ (E4.1–E4.3)**
1. Gộp nhãn bằng file khóa; tính Fleiss' κ trên 50 mẫu chung và Cohen's κ cho từng cặp; chốt nhãn bằng đa số.
2. Bộ chấm tự động: NLI đa ngữ và/hoặc LLM-judge (mô hình mở). Đo độ khớp với nhãn tay. Nếu khớp tốt thì ước lượng tỉ lệ ảo giác trên toàn bộ test1000.
3. E4.3: precision/recall của việc từ chối trên các output E3.x.
- **Đầu ra:** `results/hallucination/E4.1–E4.3.json` và bảng phân bố nhãn.

**T3-ALL-02 · Cả nhóm · N5–N6 · 2h · BB: Viết milestone (≤ 4 trang)**
1. Viết kết quả baseline (bảng từ T2), tiến độ so với kế hoạch, khó khăn (căn chỉnh PhoBERT, quota GPU...) và kế hoạch còn lại. Dàn ý ở [06](06-bao-cao-acl-va-thuyet-trinh.md).
2. Đọc chéo trước hết N6.

**T3-ALL-03 · Cả nhóm · N6 · 1h · BB: Review chéo lần 1**
1. Mỗi người trình bày module của mình 15 phút (kiến trúc, hàm chính, kết quả). Hai người còn lại đặt câu hỏi kiểu vấn đáp và ghi vào [07](07-on-tap-van-dap.md).

**T3-TV1-04 · TV1 · N5–N7 · 1h · BB: Viết, biên tập và nộp milestone**
1. Ghép bài, kiểm tra 4 trang, xuất PDF, nộp, rồi commit vào `reports/milestone/`.

**T3-ALL-04 · Cả nhóm · N7 · 0,5h · BB: Tổng kết tuần 3**
1. Đóng băng kết quả v2. Tag `v0.3-milestone`. Tạo issue cho T4.

### 9.3 Definition of Done tuần 3

- [ ] Milestone đã nộp đúng hạn.
- [ ] Có kết quả E5.1 (LoRA), E4.1–E4.3 (ảo giác, κ), ablation E1.5, E1.6, E2.9, E2.10.
- [ ] Phân tích lỗi QA và retrieval đã có hình và ví dụ. Demo v1 chạy được.
- [ ] Đã có buổi review chéo lần 1, câu hỏi đã ghi vào docs/07.

---

## 10. Tuần 4: hoàn thiện (tuần nhẹ nhất)

**Mục tiêu:** báo cáo cuối hoàn chỉnh, slide, demo bản cuối kèm video dự phòng; repo tái lập được; tập thuyết trình và vấn đáp.

### 10.1 Tóm tắt

| ID | Người | Ngày | Giờ | Ưu tiên | Việc |
|---|---|---|---|---|---|
| T4-ALL-01 | Cả nhóm | N1–N3 | 3 | BB | Viết báo cáo cuối (phần của mình) |
| T4-ALL-02 | Cả nhóm | N4 | 1 | BB | Review chéo toàn bộ báo cáo |
| T4-ALL-03 | Cả nhóm | N5–N6 | 1 | BB | Tập thuyết trình 2 lượt |
| T4-ALL-04 | Cả nhóm | N6–N7 | 1 | BB | Mock vấn đáp, tag bản cuối |
| T4-TV1-01 | TV1 | N3–N5 | 1 | BB | Viết và biên tập báo cáo cuối |
| T4-TV1-02 | TV1 | N3 | 1 | BB | Rà sổ thí nghiệm, đối chiếu số liệu |
| T4-TV2-01 | TV2 | N1–N3 | 1,5 | BB | Tái lập: README, `make_tables`, `make_figures`, dọn code |
| T4-TV3-01 | TV3 | N2–N4 | 1 | BB | Slide |
| T4-TV3-02 | TV3 | N3–N5 | 1 | BB | Demo bản cuối và video dự phòng |

### 10.2 Chi tiết từng bước

**T4-ALL-01 · Cả nhóm · N1–N3 · 3h · BB: Viết báo cáo cuối**
1. Mỗi người viết phần của mình theo bảng phân công ở [06 §5](06-bao-cao-acl-va-thuyet-trinh.md#5-báo-cáo-cuối-8-trang): Method (QA, LoRA: TV1; retrieval: TV2; RAG: TV3), Experiments, Analysis (ablation, lỗi, ảo giác, ví dụ tốt và xấu).
2. Viết các mục bắt buộc ngoài 8 trang: Limitations (TV2), Đóng góp thành viên kèm % (TV1), Khai báo sử dụng AI (TV1).

**T4-TV2-01 · TV2 · N1–N3 · 1,5h · BB: Tái lập**
1. `scripts/report/make_tables.py` và `make_figures.py` sinh lại **toàn bộ** bảng và hình từ `results/`.
2. README: cài đặt, tải dữ liệu, huấn luyện, đánh giá, tái tạo bảng, chạy demo, link checkpoint và index.
3. Dọn code: docstring, xóa code chết, `ruff` sạch, `pytest` xanh. Đánh dấu rõ các đoạn adapted.

**T4-TV1-02 · TV1 · N3 · 1h · BB: Rà sổ thí nghiệm**
1. Mọi con số trong báo cáo phải có trong `results/*.json` và sổ đăng ký, khớp đến chữ số thập phân. Thí nghiệm bị bỏ thì đánh dấu `bỏ`.

**T4-TV3-01 · TV3 · N2–N4 · 1h · BB: Slide**
1. Làm khung slide theo dàn ý ở [slides/README.md](../slides/README.md). Mỗi người làm slide phần mình. TV3 ghép và thống nhất phong cách.

**T4-TV1-01 · TV1 · N3–N5 · 1h · BB: Viết và biên tập báo cáo cuối**
1. Ghép bài, kiểm tra giới hạn 8 trang, format ACL (final, A4, tên và MSSV), \citet/\citep, tên file `NhomXX_DeTai10.pdf`, rồi commit vào `reports/final/`.

**T4-TV3-02 · TV3 · N3–N5 · 1h · BB: Demo bản cuối và video**
1. Chốt 5 câu hỏi demo (2 ViQuAD, 2 quy chế, 1 câu phải từ chối). Quay video dự phòng 2–3 phút. Chuẩn bị chế độ CPU (BM25 + reader) trong trường hợp không có GPU.

**T4-ALL-02 · Cả nhóm · N4 · 1h · BB: Review chéo báo cáo**
1. Mỗi người đọc **toàn bộ** báo cáo, kiểm tra tính nhất quán, số liệu, trích dẫn và lỗi chính tả. Mục tiêu phụ là ai cũng hiểu phần của người khác để chuẩn bị vấn đáp.

**T4-ALL-03 · Cả nhóm · N5–N6 · 1h · BB: Tập thuyết trình**
1. Tập 2 lượt có bấm giờ (10–12 phút), có demo thật. Sửa slide sau lượt 1.

**T4-ALL-04 · Cả nhóm · N6–N7 · 1h · BB: Mock vấn đáp**
1. Hỏi chéo theo [07](07-on-tap-van-dap.md). Mỗi người khoảng 7 phút, có một câu về phần của người khác, và người hỏi chọn ngẫu nhiên một đoạn code để người được hỏi giải thích.
2. Tag `v1.0-ban-cuoi`, cập nhật trạng thái trong `CLAUDE.md`.

### 10.3 Definition of Done tuần 4

- [ ] Báo cáo cuối hoàn chỉnh (≤ 8 trang nội dung, đủ các mục bắt buộc), có PDF.
- [ ] Slide xong và đã tập 2 lượt. Demo bản cuối và video dự phòng đã sẵn sàng.
- [ ] Repo tái lập được: README đầy đủ, `make_tables` sinh lại bảng chính, test xanh.
- [ ] Đã mock vấn đáp cho cả 3 người.

---

## 11. Tuần 5–6: dự phòng theo lịch chính thức

| Tuần | Việc | Người |
|---|---|---|
| T5 | Nộp bản nháp (không chấm) → nhận góp ý → sửa. Bổ sung phân tích nếu còn thiếu (ưu tiên những thí nghiệm TC đã bỏ ở T3) | Cả nhóm (TV1 điều phối) |
| T5 | Commit nhỏ đều đặn: sửa báo cáo, bổ sung test, làm rõ docstring, cập nhật docs | Cả nhóm |
| T6 | Nộp bản cuối `NhomXX_DeTai10.pdf`, link repo, slide; thuyết trình và demo; vấn đáp | Cả nhóm |
| T6 | Trước buổi vấn đáp: mỗi người ôn lại phần mình và đọc lại docs/07 trong 30 phút | Từng người |

---

## 12. Đường găng và phụ thuộc

```mermaid
flowchart LR
  A["T1-TV1-01<br/>Tải ViQuAD"] --> B["T1-TV1-04<br/>Split + JSONL"]
  B --> C["T1-TV2-05<br/>Kho + qrels"]
  B --> D["T1-TV1-05<br/>Tiền xử lý XLM-R"]
  E["T1-TV2-04<br/>normalize / segment"] --> F["T1-TV2-06<br/>BM25"]
  C --> G["T1-TV2-08<br/>BM25 đầu tiên"]
  F --> G
  D --> H["T1-TV1-07, T2-TV1-01<br/>Fine-tune XLM-R"]
  H --> I["T2-TV1-04<br/>predictor"]
  K["T1-TV3-01<br/>Chọn LLM"] --> J["T2-TV3-01<br/>Pipeline RAG"]
  G --> J
  L["T2-TV2-01..04<br/>Dense + hybrid"] --> M["T2-ALL-03<br/>Ngày tích hợp"]
  J --> M
  I --> M
  M --> N["T2-TV3-04<br/>Ma trận RAG"]
  P["T2-TV1-07<br/>Dữ liệu SFT"] --> Q["T3-TV1-01<br/>QLoRA"]
  N --> O["T3-ALL-01, T3-TV3-02<br/>Ảo giác"]
  Q --> O
  O --> R["T3: Milestone"]
  R --> S["T4: Báo cáo cuối"]
```

Những điểm dễ gây tắc nghẽn và cách gỡ:
- **Split dữ liệu (T1-TV1-04, N4)** chặn kho đoạn văn và tiền xử lý. Trước N4, TV2 và TV3 làm trên `data/samples`.
- **Pipeline RAG (T2-TV3-01)** cần retriever. TV3 dùng BM25 từ T1 hoặc mock, không chờ dense.
- **Ngày tích hợp (T2-N4)** nếu trễ thì còn N5 làm đệm. Ma trận RAG (N5–N6) chạy trước với BM25 và dense, hybrid chạy bổ sung sau.
- **LoRA** cần dữ liệu SFT (T2-N6) và BM25 để lấy đoạn nhiễu (đã có từ T1).

## 13. Rủi ro và phương án

| # | Rủi ro | Khả năng | Ảnh hưởng | Phòng ngừa | Phương án B | Theo dõi |
|---|---|---|---|---|---|---|
| R1 | Chưa được cấp UIT-ViQuAD 2.0 chính thức | TB | Cao | Gửi đơn ngày N1, dùng bản mirror trên HF | Tiếp tục dùng mirror, ghi rõ nguồn và phiên bản | TV1 |
| R2 | Tách từ hoặc căn chỉnh span PhoBERT bị lỗi | Cao | TB | Làm XLM-R trước; test round-trip; thống kê số ca lệch biên | Báo cáo PhoBERT trên tập căn chỉnh được, nêu trong Limitations | TV1 |
| R3 | Hết quota GPU hoặc phiên Kaggle/Colab bị ngắt | TB | Cao | Lịch GPU, chạy base trước, fp16 hoặc 4-bit, lưu checkpoint mỗi epoch lên HF Hub, dùng 3 tài khoản | Giảm max_length/số epoch, dùng tập con, bỏ mô hình large | TV2 |
| R4 | LLM tiếng Việt kém hoặc không chịu "chỉ trả lời dựa trên ngữ cảnh" | TB | TB | Smoke test ở T1; prompt v1 có few-shot | Đổi sang LLM dự phòng; hậu xử lý câu trả lời | TV3 |
| R5 | LLM trả lời dài dòng nên EM thấp | Cao | Thấp | Prompt yêu cầu trả lời ngắn; báo cáo thêm F1, Contain và đánh giá tay | Phân tích riêng hiện tượng này trong báo cáo | TV3 |
| R6 | Tích hợp chậm vì lệch giao diện | TB | Cao | Chốt schema ở T1-N3; dùng `data/samples` và mock; có test end-to-end | Dùng N5 của T2 làm đệm | TV2 |
| R7 | Thành viên bận hoặc ốm | TB | TB | Reviewer là người dự phòng; có doc module | Chuyển task TC sang trạng thái bỏ | Cả nhóm |
| R8 | Bị phát hiện trùng lặp code (MOSS/JPlag) | Thấp | Rất cao | Tự viết; ghi nguồn đoạn tham khảo | — | Cả nhóm |
| R9 | Trễ ở T3–T4 | TB | TB | Ưu tiên BB > MR > TC; đóng băng kết quả cuối T2 | Bỏ E1.4, E2.11, E3.7, E5.2, E6.3 | TV1 |
| R10 | Văn bản quy chế là PDF scan hoặc dùng bảng mã cũ (TCVN3/VNI) | TB | Thấp | Chọn bản có lớp text hoặc DOCX; kiểm tra dấu sau khi trích | Chỉ dùng phần trích được, không làm OCR | TV2 |
| R11 | Một thành viên vấn đáp dưới 4/10 | Thấp | Rất cao | Review PR chéo, review chéo ở T3, mock 2 vòng, docs/07 | Ôn tập trung vào phần yếu trong T5–T6 | Cả nhóm |

## 14. Ngân sách GPU

| Việc | GPU-giờ ước tính (T4) | Tuần |
|---|---|---|
| E1.0 smoke và E1.1, E1.2 (base, 3 epoch) | 3–4 | T1–T2 |
| E1.3 hoặc E1.4 (large) | 4–6 | T2 |
| E1.5–E1.7 (sweep và ablation, 1 epoch hoặc tập con) | 3–4 | T2–T3 |
| E2.4–E2.6 (encode kho bằng 3 model) và kho quy chế | 1 | T2 |
| E3.x (1.000 câu × khoảng 8 cấu hình, 4-bit) | 5–8 | T2 |
| E4.2 (bộ chấm tự động) | 1–2 | T3 |
| E5.1–E5.2 (QLoRA và đánh giá) | 4–6 | T3 |
| Demo và dự phòng | 3 | T2–T4 |
| **Tổng** | **khoảng 25–35** | |

Quota Kaggle miễn phí vào khoảng **30 giờ GPU mỗi tuần cho mỗi tài khoản** (kiểm tra lại quota hiện tại). 3 tài khoản là đủ dư. Job dài nên chạy bằng "Save & Run All" để chạy nền. Mẹo cụ thể ở [04 §9](04-thi-nghiem-va-danh-gia.md#9-chạy-trên-kagglecolab).

## 15. Điều kiện để nộp mỗi mốc (tóm tắt)

- **Proposal:** đủ 6 nội dung bắt buộc, ≤ 2 trang, chế độ final, có tên và MSSV, nộp PDF.
- **Milestone:** có kết quả baseline (bảng), tiến độ, khó khăn, kế hoạch còn lại, ≤ 4 trang.
- **Bản cuối:** đủ 11 mục theo đề, ≤ 8 trang nội dung, có Limitations và Đóng góp thành viên, `NhomXX_DeTai10.pdf`.
- Checklist đầy đủ ở [06 §7](06-bao-cao-acl-va-thuyet-trinh.md#7-checklist-trước-khi-nộp).

## 16. Theo dõi tiến độ

- Mỗi task là một GitHub Issue có ID ở tiêu đề, nhãn `tv1`/`tv2`/`tv3`, `tuan-1`…`tuan-4`, `bat-buoc`/`mo-rong`/`tuy-chon`. Gắn GitHub Milestone tương ứng (Proposal / Milestone / Final).
- Dùng GitHub Projects với các cột Todo → In progress → Review → Done. PR ghi `Closes #<issue>`.
- Cuối tuần: cập nhật cột "Xong" ở [00 §4](00-tong-quan-de-tai.md#4-checklist-yêu-cầu-và-cách-nhóm-thực-hiện), trạng thái trong `CLAUDE.md`, và sổ thí nghiệm.

## 17. Nhật ký thay đổi kế hoạch

| Ngày | Phiên bản | Thay đổi | Lý do | Người |
|---|---|---|---|---|
| 05/11/2026 | v1 | Tạo kế hoạch 4 tuần, khung thư mục và tài liệu | Khởi động dự án (Claude Code hỗ trợ soạn, nhóm cần duyệt lại) | _(điền)_ |
