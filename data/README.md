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
| UIT-ViQuAD 2.0 | Bản chính thức: đăng ký với nhóm UIT NLP (ngày gửi: __/__). Bản mirror đang dùng: _(ghi id dataset trên Hugging Face và ngày tải)_ | Chỉ dùng cho học tập và nghiên cứu, **không phân phối lại**. Trích dẫn bài báo gốc | TV1 |
| Quy chế đào tạo | Quy chế đào tạo bậc đại học tại ĐHQGHN ban hành kèm Quyết định số 3626/QĐ-ĐHQGHN ngày 21/10/2022 của Giám đốc ĐHQGHN. Nguồn công khai từ cổng thông tin ĐHQGHN / Trường ĐH Công nghệ (VNU-UET). | Văn bản công khai, đã ghi nguồn đầy đủ | TV3 thu thập, TV2 xử lý |

## Cách chuẩn bị (dự kiến, cập nhật khi các script hoàn thành)

```bash
python scripts/data/download_viquad.py --config configs/base.yaml      # -> data/raw/viquad2/
python scripts/data/prepare_viquad.py  --config configs/base.yaml      # -> data/processed/viquad/{train,val,test}.jsonl
python scripts/data/build_corpus.py    --config configs/base.yaml      # -> data/processed/corpus/viquad_corpus.jsonl + qrels
python scripts/data/prepare_quyche.py  --config configs/base.yaml      # -> data/processed/corpus/quyche_corpus.jsonl
```

## Data card (điền ở task T1-TV1-02)

| Split | Số bài viết | Số đoạn | Số câu hỏi | % không có đáp án | Độ dài đoạn TB (âm tiết) | Độ dài đáp án TB (âm tiết) |
|---|---|---|---|---|---|---|
| train | | | | | | |
| val (tách từ train theo title) | | | | | | |
| test (= dev chính thức) | | | | | | |
| Kho ViQuAD (gộp mọi split) | — | | — | — | | — |
| Kho quy chế | (số văn bản) | (số chunk) | (số câu tự soạn) | | | |

Thống kê thêm cần có:
- Phân phối loại câu hỏi (gì / ai / khi nào / ở đâu / bao nhiêu / tại sao / như thế nào / khác).
- Tỉ lệ đoạn văn dài hơn 256 token PhoBERT và 384 token XLM-R. Con số này quyết định `max_length` và `doc_stride`.
- Số mẫu có `answer_start` lệch với văn bản sau chuẩn hóa (phải bằng 0 sau khi sửa).

## Lịch sử phiên bản dữ liệu

| Ngày | Phiên bản | Thay đổi | Người |
|---|---|---|---|
| | v0 | Tạo split lần đầu (seed 42) | TV1 |
