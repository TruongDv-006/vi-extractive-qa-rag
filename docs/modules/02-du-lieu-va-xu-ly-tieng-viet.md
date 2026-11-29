# Module 02: Dữ liệu và xử lý tiếng Việt

## 1. Mục tiêu

Chuẩn bị dữ liệu **đúng, cố định và tái lập được** cho cả hai hệ thống:
- UIT-ViQuAD 2.0: chuyển sang JSONL, chia split theo bài viết, sinh kho đoạn văn và qrels.
- Kho quy chế đào tạo: trích văn bản, nhận diện cấu trúc Chương/Điều/Khoản, chia chunk, cùng bộ câu hỏi tự soạn.
- Các hàm **chuẩn hóa tiếng Việt** dùng chung: NFC, dấu thanh, tách từ, tokenizer cho BM25.

## 2. Phụ trách

| Phần | Chủ | Reviewer | Tuần | Task |
|---|---|---|---|---|
| `data/viquad.py`, `download_viquad`, `prepare_viquad`, EDA ViQuAD, `data/samples` | TV1 | TV2 | T1 | T1-TV1-01…04 |
| `text/*`, `data/corpus.py`, `build_corpus` | TV2 | TV3 | T1 | T1-TV2-04, 05 |
| `data/quyche.py`, `data/chunking.py`, `prepare_quyche` | TV2 | TV3 | T2 | T2-TV2-05, 06 |
| Thu thập văn bản quy chế | TV3 | — | T1 | T1-TV3-05 |
| `data/manual/quyche_qa_test.jsonl` | Cả nhóm | TV2 gom | T2 | T2-ALL-04 |

## 3. Cây file

```
data/
├── README.md                   nguồn, giấy phép, data card, phiên bản
├── raw/viquad2/                (ignore) JSON gốc
├── raw/quyche/                 (ignore) PDF/DOCX gốc
├── interim/                    (ignore) quyche_text/*.txt, viquad_segmented/ (cache tách từ)
├── processed/                  (ignore) viquad/, corpus/, qrels/, sft/
├── samples/                    (commit) viquad_sample.jsonl, corpus_sample.jsonl, qrels_sample.jsonl, quyche_sample.jsonl
└── manual/                     (commit) quyche_qa_test.jsonl
src/viqa/text/
├── __init__.py
├── normalize.py                T1·TV2
├── segment.py                  T1·TV2
├── tokenize.py                 T1·TV2
└── resources/stopwords_vi.txt  T3·TV2 (ghi nguồn danh sách)
src/viqa/data/
├── __init__.py
├── viquad.py                   T1·TV1
├── corpus.py                   T1·TV2
├── quyche.py                   T2·TV2
└── chunking.py                 T2·TV2
scripts/data/
├── download_viquad.py          T1·TV1
├── prepare_viquad.py           T1·TV1
├── build_corpus.py             T1·TV2
└── prepare_quyche.py           T2·TV2
notebooks/eda/
├── 01_tv1_eda-viquad.ipynb     T1·TV1
└── 02_tv2_eda-quyche.ipynb     T2·TV2
```

## 4. Đặc tả từng file

### 4.1 `src/viqa/text/`

| File | Thành phần chính | Vào → Ra | Ghi chú |
|---|---|---|---|
| `normalize.py` | `normalize_unicode(text)`: NFC, thay khoảng trắng đặc biệt (NBSP, tab) bằng dấu cách, bỏ ký tự ẩn (zero-width, BOM), gộp khoảng trắng, strip. `normalize_tone(text)`: thống nhất vị trí dấu thanh với các vần `oa`, `oe`, `uy` (vd. "hoà" → "hòa", "thuỷ" → "thủy", "khoẻ" → "khỏe") bằng bảng ánh xạ. `normalize_for_match(text)`: gọi `normalize_unicode` và `normalize_tone`, rồi lowercase, bỏ dấu câu (gồm dấu ngoặc kép cong, dấu ba chấm, gạch ngang dài), gộp khoảng trắng | str → str | **Không bỏ dấu tiếng Việt.** Hàm phải idempotent. Chọn kiểu đặt dấu chiếm đa số trong ViQuAD (đếm ở EDA, task T1-TV1-02) |
| `segment.py` | `segment(text, backend)` trả chuỗi mà các âm tiết trong một từ nối bằng `_` (vd. "Hà_Nội là thủ_đô"); `segment_batch`. Backend: `vncorenlp` (RDRSegmenter, khởi tạo một lần, cần Java), `pyvi` (nhanh), `underthesea`. Cache theo hash của chuỗi | str → str | PhoBERT và vietnamese-bi-encoder **bắt buộc** dùng `vncorenlp` để khớp với lúc pretrain |
| `tokenize.py` | `tokenize_for_bm25(text, mode, stopwords)`: gọi `normalize_for_match`, rồi `syllable` thì tách theo khoảng trắng, `word` thì `segment` trước rồi tách; tùy chọn bỏ stopword. `load_stopwords()` | str → list[str] | Câu hỏi và đoạn văn phải dùng **cùng** một tokenizer |
| `resources/stopwords_vi.txt` | Danh sách stopword tiếng Việt (mỗi dòng một từ, đã NFC) | — | Ghi nguồn ở dòng đầu (comment `#`) |

### 4.2 `src/viqa/data/`

| File | Thành phần chính | Vào → Ra | Ghi chú |
|---|---|---|---|
| `viquad.py` | `load_raw(path_or_hf_id)`: đọc bản mirror dạng phẳng (mỗi dòng một câu hỏi; hỗ trợ cả JSON lồng `data → paragraphs → qas`) thành bản ghi theo [03 §3.1](../03-luong-du-lieu-va-giao-dien.md#31-câu-hỏi-qa-dataprocessedviquadtrainvaltestjsonl-tv1). `fix_answer_start(context, answer_text, orig_start)`: sau khi NFC, tìm lần xuất hiện của đáp án gần `orig_start` nhất. `assign_ids(records)`: gán `doc_id`/`pid` theo [03 §4](../03-luong-du-lieu-va-giao-dien.md#4-quy-ước-id). `split_by_title(records, val_ratio, seed)`. `compute_stats(records)` cho data card | JSON gốc → list bản ghi | Kiểm tra `context[start:start+len(text)] == text` cho mọi đáp án. Đếm và báo số mẫu phải sửa offset |
| `corpus.py` | `build_viquad_corpus(split_files)`: gom các đoạn duy nhất (khóa là `pid`, khử trùng theo văn bản NFC), sinh qrels cho val và test. `load_corpus(path)`. `corpus_stats()` | Split JSONL → corpus và qrels | Kho gồm đoạn văn của **mọi** split (giống truy hồi mở trên toàn kho) |
| `quyche.py` | `extract_text(file)`: PDF dùng pymupdf, DOCX dùng python-docx, trả text theo trang. `clean(text)`: bỏ header, footer, số trang, nối dòng bị ngắt, sửa gạch nối, NFC. `detect_legacy_encoding(text)`: cảnh báo nếu có dấu hiệu bảng mã TCVN3 hoặc VNI (ký tự lạ). `parse_structure(text)`: regex nhận diện `Chương [IVXLC]+`, `Điều \d+\.`, khoản `^\d+\.`, điểm `^[a-zđ]\)` và trả cây Chương → Điều → Khoản → Điểm kèm số trang | File → list Điều (có Khoản) | Không làm OCR. Ghi rõ văn bản nào đã dùng trong data/README.md |
| `chunking.py` | `chunk_by_structure(articles, max_words=300)`: mỗi Điều là một chunk nếu ≤ `max_words`, ngược lại tách theo Khoản; **gắn tiền tố** "Điều X. <tên điều>" vào mỗi chunk; giữ `meta`. `sliding_window(text, size, stride)` làm phương án dự phòng (E6.3). `make_chunk_id(...)` theo quy ước ID | list Điều → passages (3.2) | Có test regex trên đoạn trích mẫu `tests/fixtures/quyche_snippet.txt` |

### 4.3 `scripts/data/`

| Script | Việc làm | Vào → Ra |
|---|---|---|
| `download_viquad.py` | Tải UIT-ViQuAD 2.0 từ HF Hub (`data.viquad.hf_id`) hoặc chép từ file chính thức (`data.viquad.local_path`); ghi `SOURCE.txt` gồm nguồn, ngày tải, checksum | → `data/raw/viquad2/` |
| `prepare_viquad.py` | `load_raw` → NFC và sửa offset → gán ID → tách val theo title → ghi các split; in thống kê cho data card | `raw/viquad2` → `processed/viquad/{train,val,test}.jsonl` |
| `build_corpus.py` | Gọi `build_viquad_corpus` | `processed/viquad/*` → `processed/corpus/viquad_corpus.jsonl`, `processed/qrels/viquad_{val,test}.jsonl` |
| `prepare_quyche.py` | `extract_text` → `clean` → `parse_structure` → `chunk_by_structure`; ánh xạ `article_refs` trong `data/manual/quyche_qa_test.jsonl` sang `gold_pids` | `raw/quyche` + `manual/` → `processed/corpus/quyche_corpus.jsonl`, `processed/qrels/quyche_test.jsonl` |

### 4.4 Dữ liệu nhỏ có commit

| File | Nội dung | Người |
|---|---|---|
| `data/samples/viquad_sample.jsonl` | 30–50 câu hỏi do nhóm tự soạn trên 8–10 đoạn Wikipedia (CC BY-SA, ghi nguồn), khoảng 10 câu không có đáp án; đúng schema 3.1 | TV1 |
| `data/samples/corpus_sample.jsonl`, `qrels_sample.jsonl` | Các đoạn ở trên cộng 100–200 đoạn nhiễu; qrels tương ứng | TV2 |
| `data/samples/quyche_sample.jsonl` | 5–10 chunk trích từ văn bản quy chế công khai | TV2 |
| `data/manual/quyche_qa_test.jsonl` | 60–90 câu hỏi quy chế (schema 3.4), khoảng 15% không có trong quy chế | Cả nhóm |

## 5. Cấu hình (`configs/base.yaml`, mục `data:` và `text:`)

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `data.viquad.hf_id` / `revision` / `local_path` | `taidng/UIT-ViQuAD2.0` / `406f09a45cc106a8f7b7fd0c25078883fe58cb1f` / `null` | Nguồn tải (mirror HF, cố định revision) |
| `data.val_ratio` | 0.1 | Tỉ lệ số **bài viết** của train được tách làm val |
| `data.split_seed` | 42 | |
| `data.test_source` | `dev` | Test lấy từ dev chính thức |
| `data.quyche.files` | `[]` | Danh sách file trong `raw/quyche/` |
| `data.quyche.chunk.mode` / `max_words` / `window` / `stride` | `structure` / 300 / 200 / 100 | Cách chia chunk |
| `text.segmenter` | `vncorenlp` | |
| `text.tone_normalization` | `true` | |
| `text.stopwords` | `false` | Bật khi làm ablation E2.9 |

## 6. Lệnh chạy dự kiến

```bash
python scripts/data/download_viquad.py --config configs/base.yaml
python scripts/data/prepare_viquad.py  --config configs/base.yaml
python scripts/data/build_corpus.py    --config configs/base.yaml
python scripts/data/prepare_quyche.py  --config configs/base.yaml --set data.quyche.chunk.max_words=300
```

## 7. Kiểm thử

| Test | Nội dung |
|---|---|
| `test_normalize.py` | Chuỗi NFD và NFC cho cùng kết quả; các cặp dấu thanh ("hoà"/"hòa", "thuỷ"/"thủy"); bỏ dấu câu nhưng giữ dấu tiếng Việt; `f(f(x)) == f(x)`; chuỗi rỗng |
| `test_segment.py` | Định dạng `_`; không làm mất âm tiết; cache trả cùng kết quả (test cần VnCoreNLP thì đánh dấu `slow`) |
| `test_viquad_split.py` | Không có title nào ở cả train và val; mọi `answer_start` hợp lệ; chạy hai lần cho cùng split và cùng ID |
| `test_corpus.py` | `pid` duy nhất; mọi `pid` trong qrels có trong kho; đoạn trùng nội dung được gộp |
| `test_chunking.py` | Nhận diện đúng Chương/Điều/Khoản trên đoạn mẫu; chunk không vượt `max_words` (trừ khi một Khoản đơn lẻ đã dài hơn); có tiền tố "Điều X." |

## 8. Lưu ý kỹ thuật

- **NFC có thể làm đổi độ dài chuỗi**, vì ký tự tổ hợp được gộp lại, nên `answer_start` gốc có thể lệch. Luôn tính lại offset sau khi chuẩn hóa và chạy assert kiểm tra.
- **Chỉ lưu dữ liệu ở dạng NFC.** Dấu thanh, lowercase và bỏ dấu câu chỉ áp dụng khi so khớp, đánh index hoặc tính metric, không ghi đè vào dữ liệu.
- `answer_start` trong dữ liệu gốc đôi khi lệch vài ký tự. Tìm lần xuất hiện gần nhất và đếm số ca phải sửa (ghi vào data card).
- Chia split **theo title** chứ không chia theo câu hỏi, vì nhiều câu hỏi dùng chung một đoạn văn.
- PDF quy chế: chọn bản có lớp text. Nếu text bị lỗi font (bảng mã cũ) thì tìm bản DOCX hoặc HTML trên website trường. Bảng biểu trong PDF dễ vỡ cấu trúc, nên kiểm tra thủ công vài chunk.
- VnCoreNLP: khởi tạo **một lần** (tốn vài giây), xử lý theo lô, cache kết quả tách từ của kho vào `data/interim/`.

## 9. Definition of Done

- [ ] Split v0 cố định, data card đã điền, data/README.md có nguồn và phiên bản (T1).
- [ ] Kho ViQuAD và qrels nhất quán, test xanh (T1).
- [ ] `data/samples/` đã commit và dùng được cho test của mọi module (T1).
- [ ] Kho quy chế đã chunk, có bộ câu hỏi và qrels (T2).

## 10. Câu hỏi vấn đáp liên quan

NFC khác NFD thế nào? Vì sao chia split theo title? Vì sao PhoBERT cần RDRSegmenter? Chuẩn hóa dấu thanh ảnh hưởng thế nào đến BM25 và EM? Regex nhận diện Điều/Khoản xử lý những ngoại lệ nào? (xem thêm [07](../07-on-tap-van-dap.md))

## Kiểm tra quy chế tuần 2 (26/11/2026)

`prepare_quyche --config configs/base.yaml --validate-only` kiểm tra qid/nội dung trùng, kiểu dữ liệu, tác giả/loại câu hỏi và tính nhất quán answerable/answer/article_refs. Không tự bổ sung nhãn thiếu. Báo cáo ở `results/data/quyche_qa_validation.json`.

Ánh xạ nhãn nằm trong `viqa.data.quyche_qa`; trường metadata bổ sung `clause_numbers` giúp ánh xạ một Khoản về chunk Điều ngắn. Khi nhiều văn bản cùng số Điều, script từ chối tham chiếu mơ hồ; có thể chỉ rõ `document_id`. Khi tách Điều dài, giữ phần dẫn nhập trong mỗi chunk. Parser giữ điểm a), b) dù dòng trước không có dấu chấm.

Bản PDF có lớp chữ do người dùng cung cấp: `3626_21.10.2022quy-che-dao-tao-dai-hoc-tai-dhqghn-ap-dung-tu-khoa-qh2022.pdf`, 52 trang; thay bản scan 53 trang. `quyche_preparation.json` ghi SHA-256, số trang, ký tự, Điều và chunk. Có 51 Điều, 145 chunk, 25 câu hỏi (18 có đáp án, 7 không có).

Đã đối chiếu và sửa nhãn TV3 theo PDF, giữ nguyên qid/tác giả. Nhật ký before/after nằm trong `results/data/quyche_label_corrections.json`; nhật ký ban đầu được lưu cùng kết luận đối chiếu nguồn ngày 27/11/2026. Các câu hỏi về trần 14 tín chỉ khi cảnh báo, trần 8 tín chỉ học kỳ phụ và phúc khảo 15 ngày được chuyển NoAns vì văn bản này không nêu các mức đó. Bộ 25 câu này được giữ thành snapshot smoke v1; bản hiện hành ngày 27/11/2026 có 60 câu, đã đối chiếu nguồn.

### Audit nguồn và phiên bản dữ liệu 27/11/2026

Bộ hiện hành có 60 câu (51/9 HasAns/NoAns). audit_questions kiểm tra hash bộ câu hỏi/PDF, qid, PID, trích đoạn và các đáp án được đánh dấu literal_in_gold; chuẩn hóa dấu/từ trước so khớp. Nhiều đáp án cũ là diễn giải hoặc suy luận (ví dụ 4 năm × 2), được ghi rõ loại trong audit thay vì khai là trích nguyên văn. Nhãn NoAns có lý do thiếu thông tin trong văn bản nguồn cố định. Không tuyên bố đã có người review độc lập.

prepare_quyche từ chối audit lệch phiên bản, sinh bộ hiện hành 60 câu và snapshot smoke25-v1. CI kiểm tra số lượng, NoAns 15%, không trùng và fingerprint khớp. Các kết quả QC-smoke cũ giữ nguyên cho snapshot 25; config *_60 dùng bộ hiện hành.
