# data/: dữ liệu

> **Lưu ý:** không commit dữ liệu thật. Nội dung của `raw/`, `interim/` và `processed/` đã bị `.gitignore` (chỉ giữ `.gitkeep`). Chỉ `samples/` và `manual/` (file nhỏ do nhóm tự tạo) được commit.
>
> Đặc tả xử lý: [docs/modules/02-du-lieu-va-xu-ly-tieng-viet.md](../docs/modules/02-du-lieu-va-xu-ly-tieng-viet.md). Schema từng file: [docs/03-luong-du-lieu-va-giao-dien.md](../docs/03-luong-du-lieu-va-giao-dien.md).

## Cấu trúc

| Thư mục | Nội dung | Commit? |
|---|---|---|
| `raw/viquad2/` | UIT-ViQuAD 2.0 bản gốc (JSON kiểu SQuAD 2.0) | Không |
| `raw/quyche/` | Văn bản quy chế đào tạo gốc (PDF/DOCX) | Không |
| `interim/` | Văn bản đã chuẩn hóa hoặc tách từ, text trích từ PDF | Không |
| `processed/viquad/` | `train.jsonl`, `val.jsonl`, `test.jsonl`, mỗi dòng một câu hỏi | Không |
| `processed/corpus/` | `viquad_corpus.jsonl`, `quyche_corpus.jsonl`, mỗi dòng một đoạn văn (passage) | Không |
| `processed/qrels/` | `viquad_val.jsonl`, `viquad_test.jsonl`, `quyche_test.jsonl` (câu hỏi → các đoạn đúng) | Không |
| `processed/sft/` | `train.jsonl`, `val.jsonl`: dữ liệu hội thoại để huấn luyện LoRA | Không |
| `samples/` | Mẫu nhỏ (≤ 50 câu hỏi, ≤ 200 đoạn) **do nhóm tự soạn** đúng schema, dùng cho test, CI và demo offline | **Có** |
| `manual/` | Dữ liệu nhóm gán tay, vd. `quyche_qa_test.jsonl` (bộ câu hỏi về quy chế) | **Có** |

Vì sao `samples/` phải do nhóm tự soạn: UIT-ViQuAD có giấy phép riêng, không được phân phối lại trong repo. Mẫu tự soạn có thể lấy đoạn văn từ Wikipedia tiếng Việt (CC BY-SA, nhớ ghi nguồn) rồi nhóm tự đặt câu hỏi.

## Nguồn và giấy phép

| Dữ liệu | Nguồn | Giấy phép / lưu ý | Người phụ trách |
|---|---|---|---|
| UIT-ViQuAD 2.0 | Bản mirror trên Hugging Face [`taidng/UIT-ViQuAD2.0`](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0), revision `406f09a4`, tải ngày 15/11/2026 bằng `scripts/data/download_viquad.py` (checksum trong `raw/viquad2/SOURCE.txt`). Nhóm quyết định **không xin bản chính thức** | Chỉ dùng cho học tập và nghiên cứu, **không phân phối lại**. Trích dẫn bài báo gốc (Nguyen et al., 2020; VLSP 2021-ViMRC) | TV1 |
| Quy chế đào tạo | Quy chế đào tạo bậc đại học tại ĐHQGHN ban hành kèm Quyết định số 3626/QĐ-ĐHQGHN ngày 21/10/2022 của Giám đốc ĐHQGHN. Nguồn công khai từ cổng thông tin ĐHQGHN / Trường ĐH Công nghệ (VNU-UET). | Văn bản công khai, đã ghi nguồn đầy đủ | TV3 thu thập, TV2 xử lý |

### Kiểm tra bản mirror (T1-TV1-01)

| Split trên HF | Câu hỏi | Bài viết | Đoạn | % không có đáp án | Có nhãn? |
|---|---|---|---|---|---|
| train | 28.454 | 138 | 4.101 | 32,39 | Có |
| validation (dev chính thức) | 3.814 | 19 | 557 | 30,44 | Có |
| test | 7.301 | 48 | 1.241 | — | **Không** (`answers = null`) |

- Dữ liệu ở dạng phẳng (mỗi dòng một câu hỏi), **không** lồng `data → paragraphs → qas` như SQuAD gốc. Các trường: `id`, `uit_id`, `title`, `context`, `question`, `answers{text, answer_start}`, `is_impossible`, `plausible_answers{text, answer_start}`.
- Câu không có đáp án: `answers` rỗng, `is_impossible = true`, span "gần đúng" nằm ở `plausible_answers`. Câu có đáp án: `plausible_answers = null`.
- Test không có nhãn nên **test của nhóm = split validation (dev chính thức)**, val tách 10% từ train theo title (đúng kế hoạch).
- Có 226 span (train) và 36 span (validation) bị lệch `answer_start`, phần lớn lệch 1 ký tự. Sửa ở `fix_answer_start` (T1-TV1-04).

## Cách chuẩn bị

Dữ liệu không có trong repo. Mỗi người tự tạo lại bằng script (chạy từ gốc repo, mất khoảng 1 phút):

```bash
pip install huggingface_hub pyarrow pyyaml   # tạm thời, sau này: pip install -r requirements.txt
python scripts/data/download_viquad.py       # -> data/raw/viquad2/ (+ SOURCE.txt có checksum)
python scripts/data/prepare_viquad.py        # -> data/processed/viquad/{train,val,test}.jsonl
```

Kiểm tra đã ra đúng dữ liệu của nhóm: số câu train/val/test là 24.932 / 3.522 / 3.814, và checksum
trong `data/raw/viquad2/SOURCE.txt` khớp với máy của TV1 (cùng revision `406f09a4`).

Các bước sau (dự kiến, cập nhật khi script hoàn thành):

```bash
python scripts/data/build_corpus.py    --config configs/base.yaml      # -> data/processed/corpus/viquad_corpus.jsonl + qrels
python scripts/data/prepare_quyche.py  --config configs/base.yaml      # -> data/processed/corpus/quyche_corpus.jsonl
```

## Data card (điền ở task T1-TV1-02)

| Split | Số bài viết | Số đoạn | Số câu hỏi | % không có đáp án | Độ dài đoạn TB (âm tiết) | Độ dài đáp án TB (âm tiết) |
|---|---|---|---|---|---|---|
| train | 124 | 3.588 | 24.932 | 32,32 | 178,3 | 10,1 |
| val (tách từ train theo title) | 14 | 513 | 3.522 | 32,91 | 183,8 | 9,2 |
| test (= dev chính thức) | 19 | 557 | 3.814 | 30,44 | 167,6 | 9,8 |
| Kho ViQuAD (gộp mọi split) | — | 4.658 | — | — | 177,6 | — |
| Kho quy chế | (số văn bản) | (số chunk) | (số câu tự soạn) | | | |

Số liệu từ split v0 và notebook [notebooks/eda/01_tv1_eda-viquad.ipynb](../notebooks/eda/01_tv1_eda-viquad.ipynb). Độ dài câu hỏi TB: 14,5 / 15,7 / 14,2 âm tiết (train/val/test).

Thống kê thêm:
- **Loại câu hỏi** (% trên train / val / test, quy tắc regex trong notebook):

  | gì/nào | bao nhiêu | ở đâu | như thế nào | khi nào | ai | tại sao | khác |
  |---|---|---|---|---|---|---|---|
  | 47,5 / 44,6 / 46,9 | 9,8 / 9,9 / 8,7 | 8,8 / 10,1 / 9,3 | 8,7 / 7,4 / 9,3 | 8,5 / 10,0 / 8,4 | 8,4 / 9,5 / 9,1 | 6,2 / 7,5 / 7,0 | 2,0 / 0,9 / 1,3 |

  Tỉ lệ NoAns gần như đều ở mọi loại câu hỏi (30–34% trên train).
- **Dấu thanh:** kiểu cũ ("hòa", "thủy") chiếm khoảng 81% số lần xuất hiện trong đoạn và 87% trong câu hỏi; kiểu mới ("hoá", "uỷ") vẫn có. `normalize_tone` nên đưa về kiểu cũ.
- **Độ dài token** (cặp = câu hỏi + đoạn + 4 token đặc biệt; PhoBERT tách từ bằng VnCoreNLP RDRSegmenter):

  | | Đoạn TB | Cặp p95 | Đoạn vượt giới hạn | Cặp vượt giới hạn |
  |---|---|---|---|---|
  | XLM-R (384) | 213,9 | 396 | 4,23% | 5,75% (train 5,95 / val 7,50 / test 2,86) |
  | XLM-R (512) | | | | 0,86% |
  | PhoBERT (256) | 164,1 | 307 | 8,14% | 11,13% (train 11,34 / val 14,17 / test 6,95) |

  Đề xuất: XLM-R `max_length=384`, `doc_stride=128` (khoảng 1,06 feature/câu); PhoBERT `max_length=256`, `doc_stride=128` (khoảng 1,14 feature/câu, cửa sổ trượt bắt buộc). Câu hỏi dài nhất: 75 token XLM-R, 57 token PhoBERT.
- **Offset `answer_start`:** sau khi sửa bằng `fix_answer_start`, còn **0** span lệch (đã sửa 225 span ở train gốc và 35 span ở dev, bỏ 2 span phụ không tìm thấy; không câu nào bị bỏ).
- **Căn chỉnh đáp án cho PhoBERT** (T2-TV1-03, `phobert_align.alignment_report`, RDRSegmenter thật, 1.000 câu train lấy ngẫu nhiên seed 42, 669 câu có đáp án): khôi phục **đúng nguyên văn 98,95%** (662/669), **0** đáp án bị mất, 2/137.995 từ không căn được.
  - 7 ca "lệch biên" (văn bản khôi phục rộng hơn đáp án): 5 ca biên đáp án nằm giữa từ ghép của RDRSegmenter (`lý_do`, `vào_khoảng`, `Nam_Trung`, `Video_Ghosts`, `axit_sunfuric`), đây là giới hạn của QA theo mức từ (ghi vào Limitations); 2 ca do **nhãn gốc bị cắt cụt** ("giải giáp quân Nhậ", "à những tổ chức..."). Bỏ 2 nhãn lỗi thì tỉ lệ là 99,25%.
  - Hai xử lý cần có để đạt mức này: (1) so khớp sau khi thống nhất vị trí dấu thanh, vì RDRSegmenter đổi "Cộng hòa" thành "Cộng_hoà" (không xử lý thì 798 từ không căn được, 9 đáp án bị mất, còn 96,86%); (2) tách dấu câu RDRSegmenter để dính vào chữ ("Ý.", "dặm.Mỗi", "yếu-bị"), trừ dấu nằm giữa hai chữ số.

## Lịch sử phiên bản dữ liệu

| Ngày | Phiên bản | Thay đổi | Người |
|---|---|---|---|
| 15/11/2026 | v0 | Tạo split lần đầu bằng `scripts/data/prepare_viquad.py` (seed 42, val = 10% số bài của train gốc theo title; test = dev chính thức). train 24.932 câu / 124 bài, val 3.522 / 14, test 3.814 / 19. Sửa offset 260 span, bỏ 2 span không tìm thấy, không bỏ câu nào. `qid = {train\|dev}_{uit_id}` vì ID gốc trùng giữa hai file | TV1 |

## Quy chế TV2 — 26/11/2026

Dùng bản có lớp chữ `data/raw/quyche/3626_21.10.2022quy-che-dao-tao-dai-hoc-tai-dhqghn-ap-dung-tu-khoa-qh2022.pdf` do người dùng cung cấp (52 trang). SHA-256, thống kê và cảnh báo nằm ở `results/data/quyche_preparation.json`. Đã sinh 51 Điều, 145 chunk; ngày 27/11/2026 hoàn tất 60 qrels (51 HasAns/9 NoAns), dựng BM25 quy chế ở `outputs/retrieval/quyche_bm25`. Dense quy chế đã chạy trên Kaggle và index nằm ở `outputs/retrieval/quyche_dense`.

Nhãn được đối chiếu lại PDF; nhật ký sửa ban đầu ở `results/data/quyche_label_corrections.json`, audit hiện tại ở `results/data/quyche_qa_source_audit.json`. Bộ 60 câu được soạn/soát với AI hỗ trợ, author ghi người sở hữu phần việc; không khai là review thủ công bởi thành viên. Không dùng tập test này để tune retriever. Các file raw/processed/index tiếp tục không commit.

### Bộ quy chế 60 câu — 27/11/2026

Bản hiện hành: data/manual/quyche_qa_test.jsonl, đúng 60 câu duy nhất, 51 có đáp án và 9 NoAns (15%). Đã bổ sung 35 câu, thu hẹp câu hỏi cũ bị mơ hồ; 33 câu có đáp án mới đều có chuỗi đáp án trong gold chunk. Audit từng qid, PID, trang và trích đoạn ở results/data/quyche_qa_source_audit.json. Hash nội dung JSON chuẩn tắc và SHA-256 PDF giúp phát hiện sửa dữ liệu/đổi nguồn; không bị ảnh hưởng LF/CRLF của Git.

Giữ data/manual/quyche_qa_smoke25_v1.jsonl và qrels/quyche_smoke25_v1.jsonl để tái lập QC-BM25-smoke/QC-DENSE-smoke cũ. prepare_quyche sinh cả hai phiên bản qrels. Config quyche_bm25_60.yaml/quyche_dense_60.yaml dùng bộ 60, không ghi đè số liệu 25 câu. BM25 đã kiểm tra toàn bộ 60 câu; đánh giá dense trên 60 câu là bước E6.1 tuần 3, không phải số liệu đã chạy ở tuần 2.
