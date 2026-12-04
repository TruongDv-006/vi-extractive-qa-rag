# Kịch bản demo chatbot (T4-TV3-02)

Người trình bày: **TV3 (Hoan)**. Slide "Demo trực tiếp" (trang 13/14) trong [main.tex](main.tex). Đặc tả app: [docs/modules/08](../docs/modules/08-demo-chatbot.md). Hướng dẫn chung: [docs/06 §9](../docs/06-bao-cao-acl-va-thuyet-trinh.md#9-demo).

Thời lượng: khoảng 2 phút khi demo trực tiếp, 2–3 phút cho video dự phòng.

> **Bản quyền ViQuAD:** file này chỉ ghi `qid` và chủ đề, không chép câu hỏi, ngữ cảnh hay đáp án ViQuAD. Khi demo, in câu hỏi từ file local (`data/processed/viquad/test.jsonl`, không commit) bằng lệnh ở mục 2.

## 1. Chuẩn bị (xong trước giờ thuyết trình 30 phút)

### 1a. Chế độ GPU (chính): Colab/Kaggle T4

```bash
pip install -r requirements.txt && pip install -e .                    # gradio đã có trong requirements.txt
# Cần sẵn data/processed/viquad/{train,val,test}.jsonl (prepare_viquad.py) và file PDF quy chế
# trong data/raw/quyche/ (không commit; tên file khai báo ở configs/base.yaml, data.quyche.files).
python scripts/data/build_corpus.py --config configs/base.yaml          # corpus + qrels ViQuAD
python scripts/data/prepare_quyche.py --config configs/base.yaml        # corpus + qrels quy chế
# Kho ViQuAD (khóa corpora.viquad trong demo.yaml):
#   BM25 = bm25_syllable; Hybrid = hybrid_rrf (RRF của BM25 từ + e5-base, giống E3.4/E3.8)
python scripts/retrieval/build_index.py --config configs/retrieval/bm25_syllable.yaml
python scripts/retrieval/build_index.py --config configs/retrieval/bm25_word.yaml       # cần Java/VnCoreNLP
python scripts/retrieval/build_index.py --config configs/retrieval/dense_me5_base.yaml
# Kho quy chế (khóa corpora.quyche):
#   BM25 = bm25_quyche (âm tiết); Hybrid = quyche_hybrid_60 (weighted α=0,5 của BM25 từ + BGE-M3,
#   đúng retriever của E6.2-v3). Thiếu một trong hai index thành phần thì "Hybrid" âm thầm về BM25.
python scripts/retrieval/build_index.py --config configs/retrieval/bm25_quyche.yaml
python scripts/retrieval/build_index.py --config configs/retrieval/quyche_bm25_60.yaml  # cần Java/VnCoreNLP
python scripts/retrieval/build_index.py --config configs/retrieval/quyche_bge_m3_60.yaml
# Reader (repo HF private, cần HF_TOKEN trong Secrets). Tải vào đúng thư mục trong demo.yaml:
huggingface-cli download truongdinh/viqa-xlmr-large-E1.3 --local-dir outputs/qa/E1.3
huggingface-cli download truongdinh/viqa-xlmr-base-E1.1  --local-dir outputs/qa/E1.1
python app/app.py --config configs/demo/demo.yaml --share              # tham số khác: --port (mặc định 7860)
```

- Hỏi thử 1 câu để Qwen2.5-7B nạp xong trước khi lên trình bày (lần đầu nạp mất vài phút).
- Kiểm tra link `*.gradio.live` mở được trên máy chiếu.
- Trên giao diện: kho **ViQuAD**, retriever **Hybrid RRF**, top-k **5**, bộ sinh **Qwen2.5-7B-Instruct (4-bit NF4)**.
- **Lưu ý nhãn giao diện:** nút retriever luôn ghi "Hybrid RRF (BM25 + Dense)", nhưng khi kho là **Quy chế** thì config thực tế là hybrid **weighted** α = 0,5 (BM25 từ + BGE-M3), giống E6.2-v3. Khi trình bày câu 3–5 nói "hybrid weighted", không nói "RRF".

### 1b. Chế độ CPU (dự phòng): BM25 + extractive reader

Chế độ này đã có sẵn trong code (`app/backend.py`), không cần sửa:

- Không có GPU thì app mặc định retriever **BM25** và bộ sinh **Extractive Reader: XLM-R-base (E1.1)**. Chọn LLM 4-bit trên CPU thì app báo lỗi thân thiện và gợi ý chuyển sang reader.
- Nếu chưa dựng index, backend **tự dựng BM25 âm tiết** (k1 = 1,5, b = 0,75) từ corpus trong khoảng 1 giây (đã đo trên máy nhóm: ViQuAD 4.658 đoạn khoảng 1 s, quy chế 145 đoạn 0,03 s).
- Reader cần checkpoint ở `outputs/qa/E1.1` hoặc `outputs/qa/E1.3` (lệnh tải ở mục 1a). **Lưu ý:** máy TV1 đã có thư mục `outputs/qa/E1.3` nhưng chỉ chứa file dự đoán. Nếu chưa tải checkpoint vào đó thì chọn reader E1.3 sẽ lỗi khi nạp model.
- Trên CPU nên chọn **XLM-R-large (E1.3)** vì E3.8 đã kiểm chứng reader này. Nếu quá chậm thì chuyển sang E1.1.
- **Cạm bẫy:** khi chưa có index (kể cả khi chỉ thiếu **một** index thành phần của hybrid) thì chọn "Hybrid" hay "Dense" trên giao diện vẫn **âm thầm quay về BM25 âm tiết** (backend `get_retriever` bắt `FileNotFoundError`/`ValueError`). Không được nói đang chạy hybrid nếu chưa dựng đủ index. Riêng "Dense" của kho quy chế dùng `configs/retrieval/quyche_dense.yaml` (index `outputs/retrieval/quyche_dense`, kịch bản này không dựng), nên không chọn Dense khi demo quy chế.

Chạy: `python app/app.py --config configs/demo/demo.yaml` rồi mở `http://localhost:7860`.

## 2. Năm câu hỏi demo

In câu hỏi ViQuAD từ file local (không chép vào repo):

```bash
python -c "import json,sys; [print(r['qid'], r['question'], r['answers']['text']) for r in map(json.loads, open('data/processed/viquad/test.jsonl', encoding='utf-8')) if r['qid'] in sys.argv[1:]]" dev_uit_000586 dev_uit_001137
```

| # | Kho | Câu hỏi | Thao tác | Kết quả kỳ vọng (đã kiểm tra) |
|---|---|---|---|---|
| 1 | ViQuAD | `dev_uit_000586`: chủ đề *Nouvelle-Calédonie*, hỏi về đơn vị tiền tệ | Hybrid → đổi sang **BM25** rồi hỏi lại | Đoạn đúng `vq_0139_017` ở **hạng 1 với cả BM25 âm tiết** (chạy lại trên CPU ngày 03/12) và hybrid RRF (E3.8). Reader E1.3 trả đúng đáp án vàng (E3.8). Ý cần nói: câu hỏi có từ khóa hiếm nên BM25 đủ tốt. |
| 2 | ViQuAD | `dev_uit_001137`: chủ đề *Chiến tranh Vùng Vịnh*, hỏi về khẩu hiệu của người biểu tình | **BM25** trước, sau đó **Hybrid** | BM25 âm tiết **không có** đoạn đúng `vq_0141_020` trong top-5 (đã đo trên CPU). Hybrid RRF đưa đoạn đúng lên **hạng 1**, reader E1.3 trả đúng (E3.8). Ý cần nói: dense bù lại khi câu hỏi diễn đạt khác văn bản. |
| 3 | Quy chế | `qc_q041`: "Một tiết học theo quy chế có thời lượng bao nhiêu phút?" | BM25 hoặc hybrid, top-k 5 | Vàng: **50 phút** (Điều 19). BM25 CPU và hybrid weighted (E6.2-v3) đều xếp Điều 19 ở **hạng 1**. Qwen 7B trong E6.2-v3 trả `50 phút [1]`, trích đúng Điều 19. Chỉ vào nguồn [1] trong bảng nguồn. |
| 4 | Quy chế | `qc_q047`: "Sinh viên thi hộ hoặc nhờ người thi hộ lần đầu bị kỷ luật ở mức nào?" | Như trên | Vàng: **đình chỉ học tập 1 năm** (Điều 35, Khoản 4). BM25 CPU và hybrid weighted đều xếp Khoản 4 ở **hạng 1**, Khoản 3 cùng Điều ở hạng 2. Qwen 7B trong E6.2-v3 trả `đình chỉ học tập 1 năm [1]`, trích đúng Khoản 4. |
| 5 | Quy chế | `qc_q022`: "Mức học phí cụ thể cho một tín chỉ của chương trình đào tạo chuẩn ngành Khoa học Máy tính năm học 2026 là bao nhiêu tiền?" (câu NoAns) | Như trên | Mong đợi **từ chối**. BM25 CPU trả Điều 8 và hybrid weighted trả Điều 8 Khoản 1 (Kinh phí đào tạo) ở hạng 1: cùng chủ đề, có công thức tính học phí nhưng không có mức cụ thể. Qwen 7B trong E6.2-v3 trả đúng "Không tìm thấy thông tin trong tài liệu.", không trích nguồn. Ý cần nói: truy hồi luôn trả về *một thứ gì đó*, mô hình phải tự biết từ chối. |

`app/assets/examples.json` có một ví dụ học phí, nhưng câu chữ **khác** `qc_q022` (không có "cho một tín chỉ của chương trình đào tạo chuẩn", "năm học"). Kết quả đã kiểm chứng ở trên chỉ áp dụng cho câu `qc_q022` nguyên văn, nên hãy dán đúng câu trong bảng thay vì bấm ví dụ.

**Đã kiểm chứng (03/12/2026):** câu trả lời của Qwen 7B cho câu 3–5 lấy từ lượt E6.2-v3 (`outputs/rag/E6.2-v3/quyche_test.jsonl`: retriever `quyche_hybrid` = hybrid weighted BM25 + BGE-M3, top-5, prompt v1, greedy, khoảng 2 s/câu). Cả ba câu đều đúng và được chấm đúng trong `results/rag/E6.2-v3.json` (chấm bởi LLM). Nếu trên giao diện chọn retriever khác (vd. Hybrid RRF hay BM25) thì ngữ cảnh có thể khác chút ít, nên câu trả lời không bảo đảm giống hệt.

**Phần chưa kiểm chứng (phải thử khi tập dượt):** câu trả lời của **reader** (chế độ CPU) trên câu quy chế 3–5. Reader học trên Wikipedia nên có thể trích sai hoặc không từ chối được câu 5. Nếu vậy, nói thẳng rằng đó là hạn chế đã thấy trong báo cáo (reader vẫn trả lời nhầm một phần câu NoAns), thay vì đổi câu hỏi tại chỗ.

## 3. Thứ tự thao tác (khoảng 2 phút)

1. (10 s) Mở tab **Chatbot RAG**, giới thiệu 4 lựa chọn: kho, retriever, top-k, bộ sinh. Chỉ dòng trạng thái GPU/CPU ở đầu trang.
2. (30 s) Câu 1 với BM25: đọc câu trả lời, mở bảng nguồn, chỉ đoạn có dấu "Được trích dẫn" và độ trễ.
3. (30 s) Câu 2: BM25 trượt → đổi sang Hybrid → đoạn đúng lên hạng 1. Đây là câu chốt cho slide 7.
4. (30 s) Đổi kho sang **Quy chế**, hỏi câu 3 và 4, chỉ số Điều/Khoản trong tiêu đề nguồn.
5. (20 s) Câu 5: cho thấy mô hình từ chối. Kết bằng một câu: "Có nguồn thì kiểm chứng được, không có thì từ chối."

Nếu còn thời gian: mở tab **Extractive QA**, chạy ví dụ có sẵn và chỉ đoạn được tô sáng cùng điểm null.

## 4. Phương án dự phòng

| Sự cố | Cách xử lý |
|---|---|
| Colab/Kaggle mất GPU hoặc hết phiên | Chạy app trên laptop ở chế độ CPU (mục 1b), dùng reader E1.3 |
| Không có mạng / link Gradio không mở | Mở **video dự phòng** (lưu sẵn offline trên laptop và USB) |
| Qwen 7B nạp quá lâu | Chuyển bộ sinh sang **Extractive Reader: XLM-R-large (E1.3)** ngay trên giao diện |
| Câu trả lời khác kỳ vọng | Vẫn chỉ vào bảng nguồn, giải thích lỗi theo phân tích ở slide 9–12 (RAG, quy chế, ảo giác, QLoRA); không chạy lại nhiều lần |
| Lỗi nạp reader (thư mục checkpoint rỗng) | Tải lại checkpoint bằng `huggingface-cli` (mục 1a) hoặc chọn reader còn lại |

## 5. Kịch bản video dự phòng (2–3 phút)

Quay màn hình 1080p ở chế độ GPU. Thu tiếng riêng nếu cần. Bỏ phần chờ nạp model.

| Thời điểm | Hình | Lời thoại (gợi ý) |
|---|---|---|
| 0:00–0:15 | Trang chủ app, tab Chatbot RAG | "Đây là chatbot của nhóm: chọn kho tài liệu, bộ truy hồi và bộ sinh câu trả lời." |
| 0:15–0:45 | Câu 1, BM25 | "Câu hỏi có từ khóa hiếm, BM25 tìm đúng đoạn ở hạng 1. Câu trả lời kèm nguồn [1]." |
| 0:45–1:20 | Câu 2, BM25 rồi Hybrid | "Với BM25, đoạn đúng không nằm trong top-5. Hybrid kết hợp thêm dense nên đưa đoạn đúng lên hạng 1." |
| 1:20–1:55 | Đổi kho Quy chế, câu 3 và 4 | "Trên quy chế đào tạo, câu trả lời dẫn đúng Điều 19 và Điều 35 Khoản 4." |
| 1:55–2:20 | Câu 5 | "Học phí không có trong quy chế. Hệ thống trả lời: Không tìm thấy thông tin trong tài liệu." |
| 2:20–2:40 | Tab Extractive QA, ví dụ mẫu | "Ở chế độ trích xuất, mô hình tô sáng đoạn trả lời và trả rỗng khi điểm null vượt ngưỡng τ." |

Sau khi quay: xuất MP4, lưu offline, tải lên Drive và điền link vào [README.md](README.md).
