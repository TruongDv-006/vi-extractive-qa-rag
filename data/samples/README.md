# data/samples/: dữ liệu mẫu nhỏ (có commit)

Dữ liệu mẫu **do nhóm tự soạn**, dùng cho test, CI và demo offline khi chưa có (hoặc không cần) dữ liệu ViQuAD đầy đủ. Không chứa bất kỳ dòng nào lấy từ UIT-ViQuAD.

| File | Nội dung | Người | Task |
|---|---|---|---|
| `viquad_sample.jsonl` | 50 câu hỏi (39 có đáp án, 11 không có đáp án) trên 10 đoạn Wikipedia tiếng Việt, đúng schema [docs/03 §3.1](../../docs/03-luong-du-lieu-va-giao-dien.md#31-câu-hỏi-qa-dataprocessedviquadtrainvaltestjsonl-tv1) | TV1 | T1-TV1-03 |
| `corpus_sample.jsonl`, `qrels_sample.jsonl` | _(chưa có)_ 10 đoạn trên cộng 100–200 đoạn nhiễu, và qrels | TV2 | T1-TV1-03 (phần TV2) |

## Quy ước ID trong mẫu

Tiền tố `smp_` để không trùng với ID của ViQuAD thật (`vqd_`, `vq_`):

| ID | Định dạng | Ví dụ |
|---|---|---|
| `qid` | `smp_q{n:03d}` | `smp_q007` |
| `doc_id` | `smp_{doc_idx:04d}` (`doc_idx` theo thứ tự bài trong bảng nguồn, đếm từ 0) | `smp_0001` |
| `pid` | `smp_{doc_idx:04d}_{para_idx:03d}` (mỗi bài chỉ có một đoạn nên `para_idx = 000`) | `smp_0001_000` |

`split_origin`: 7 bài đầu là `"train"`, 3 bài cuối (Quang hợp, Phở, Cà phê) là `"dev"`. Split chia theo bài viết, giống cách chia ViQuAD.

## Nguồn và giấy phép

Mọi đoạn văn trích **nguyên văn** từ phần mở đầu của bài Wikipedia tiếng Việt, giấy phép [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.vi). Lấy qua API `action=query&prop=extracts&explaintext=1&exintro=1`, truy cập ngày **15/11/2026**. Nếu dùng nhiều đoạn liên tiếp thì nối bằng một dấu cách. Văn bản đã chuẩn hóa NFC, không sửa gì khác (giữ nguyên cả cách viết dấu thanh kiểu cũ "Sao Hoả" của bài gốc). Câu hỏi và đáp án do nhóm tự đặt.

| `doc_id` | Bài (URL) | Revision (`oldid`) | Đoạn dùng (thứ tự trong phần mở đầu) | Âm tiết | `split_origin` |
|---|---|---|---|---|---|
| `smp_0000` | [Ngô Quyền](https://vi.wikipedia.org/wiki/Ngô_Quyền) | [75657449](https://vi.wikipedia.org/w/index.php?oldid=75657449) | 1–2 | 126 | train |
| `smp_0001` | [Sao Hỏa](https://vi.wikipedia.org/wiki/Sao_Hỏa) | [75685980](https://vi.wikipedia.org/w/index.php?oldid=75685980) | 1 | 146 | train |
| `smp_0002` | [Vịnh Hạ Long](https://vi.wikipedia.org/wiki/Vịnh_Hạ_Long) | [75723561](https://vi.wikipedia.org/w/index.php?oldid=75723561) | 2 | 237 | train |
| `smp_0003` | [Hồ Hoàn Kiếm](https://vi.wikipedia.org/wiki/Hồ_Hoàn_Kiếm) | [75716734](https://vi.wikipedia.org/w/index.php?oldid=75716734) | 1–2 | 164 | train |
| `smp_0004` | [Bóng đá](https://vi.wikipedia.org/wiki/Bóng_đá) | [74981543](https://vi.wikipedia.org/w/index.php?oldid=74981543) | 1 | 108 | train |
| `smp_0005` | [Mê Kông](https://vi.wikipedia.org/wiki/Mê_Kông) | [75432453](https://vi.wikipedia.org/w/index.php?oldid=75432453) | 1–2 | 128 | train |
| `smp_0006` | [Áo dài](https://vi.wikipedia.org/wiki/Áo_dài) | [75565615](https://vi.wikipedia.org/w/index.php?oldid=75565615) | 1–3 | 111 | train |
| `smp_0007` | [Quang hợp](https://vi.wikipedia.org/wiki/Quang_hợp) | [75051386](https://vi.wikipedia.org/w/index.php?oldid=75051386) | 1–2 | 187 | dev |
| `smp_0008` | [Phở](https://vi.wikipedia.org/wiki/Phở) | [75647145](https://vi.wikipedia.org/w/index.php?oldid=75647145) | 2 | 238 | dev |
| `smp_0009` | [Cà phê](https://vi.wikipedia.org/wiki/Cà_phê) | [75603129](https://vi.wikipedia.org/w/index.php?oldid=75603129) | 1 | 225 | dev |

Không bài nào trong số này có trong UIT-ViQuAD 2.0 (đã đối chiếu `title` với cả 3 split của bản mirror).

## Cách tạo

1. Tải phần mở đầu các bài qua API Wikipedia, ghi lại `revid`.
2. Chọn đoạn liên tiếp, nguyên câu, khoảng 100–240 âm tiết; chuẩn hóa NFC.
3. Tự đặt 5 câu hỏi mỗi đoạn (riêng Sao Hỏa và Phở có 6), trong đó 1–2 câu không có đáp án.
4. `answer_start` được **tính bằng code** (`str.find`, chọn đúng lần xuất hiện), không đếm tay. `tests/test_samples.py` kiểm tra lại mọi span.

## Các trường hợp biên có sẵn (dùng cho test)

| Trường hợp | Câu |
|---|---|
| Đáp án xuất hiện nhiều lần trong đoạn, đáp án vàng là lần **thứ hai** ("phở khô") | `smp_q042` |
| Đáp án xuất hiện nhiều lần, lấy lần đầu ("oxy") | `smp_q036` |
| Hai đáp án vàng hợp lệ ("Hỏa Tinh", "hành tinh đỏ") | `smp_q010` |
| Câu hỏi viết dấu thanh kiểu cũ "Hoả", đoạn văn có cả "Hỏa" và "Hoả" | `smp_q006`, `smp_q011` |
| Đáp án có dấu câu, chữ số, ký hiệu: "sắt(III) oxit", "1.969", "335 km²", "13.200 m³/s", "40%" | `smp_q007`, `smp_q012`, `smp_q013`, `smp_q027`, `smp_q011` |
| Đáp án là danh sách có dấu phẩy | `smp_q034`, `smp_q048`, `smp_q049` |
| Câu không có đáp án nhưng có span gây nhiễu (`plausible_answers`) | `smp_q005`, `smp_q011`, `smp_q020`, `smp_q030`, `smp_q035`, `smp_q044` |
| Câu không có đáp án, không có span gây nhiễu (không có trường `plausible_answers`) | `smp_q015`, `smp_q025`, `smp_q039`, `smp_q045`, `smp_q050` |
| Câu không có đáp án "bẫy": đoạn nói Hà Nội **không** có đĩa rau | `smp_q044` |
| Câu hỏi có dấu ngoặc kép | `smp_q046` |
