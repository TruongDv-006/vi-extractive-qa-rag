# Module 08: Chatbot demo (Gradio)

## 1. Mục tiêu

- Đáp ứng phần **mở rộng** *"làm chatbot demo"* và tiêu chí **"Thuyết trình và demo (10%): demo chạy được"**.
- Cho thấy cả hai hệ thống: (1) extractive QA trên đoạn văn người dùng dán vào; (2) chatbot RAG trên kho ViQuAD Wikipedia và kho **quy chế đào tạo**, có **hiển thị nguồn** đúng như đầu ra mà đề yêu cầu.

## 2. Phụ trách

- **Chủ module:** TV3 · **Reviewer:** TV1
- **Tuần:** T2 (v0, task T2-TV3-06) → T3 (v1, T3-TV3-03) → T4 (bản cuối và video, T4-TV3-02)

## 3. Cây file

```
app/
├── README.md              [có]
├── app.py                 T2–T4  giao diện Gradio Blocks
├── backend.py             T2–T3  nạp lazy và cache retriever, reader, LLM; chế độ CPU/GPU
└── assets/
    └── examples.json      T3     câu hỏi mẫu theo kho
configs/demo/demo.yaml     T2
notebooks/colab/run_demo.ipynb   T2   chạy demo trên Colab GPU với share=True
```

## 4. Giao diện

### Tab 1: Extractive QA

| Thành phần | Mô tả |
|---|---|
| Đầu vào | Ô "Đoạn văn", ô "Câu hỏi", dropdown chọn mô hình (XLM-R-base E1.1 / PhoBERT-base E1.2) |
| Đầu ra | Câu trả lời; ngữ cảnh có **tô sáng** span (`gr.HighlightedText`); điểm tin cậy; bảng top-5 n-best; nếu null thì hiển thị "Không có đáp án trong đoạn văn" kèm null score |
| Ví dụ | 3 đoạn mẫu (lấy từ `data/samples`) |

### Tab 2: Chatbot RAG

| Thành phần | Mô tả |
|---|---|
| Khung chat | `gr.Chatbot`. Mỗi lượt là một câu hỏi độc lập (không dùng lịch sử làm ngữ cảnh) |
| Điều khiển | Kho: *ViQuAD Wikipedia* / *Quy chế đào tạo*; retriever: *BM25* / *Dense* / *Hybrid*; slider top-k (1–10); bộ sinh: *LLM* / *LLM + LoRA* / *Extractive reader* |
| Nguồn | Accordion "Nguồn tham khảo": với mỗi `[i]` hiển thị tiêu đề (với quy chế là "Điều X"), điểm truy hồi, đoạn trích có tô sáng câu trả lời (nếu tìm thấy) và `pid`. Nguồn được mô hình trích dẫn thì đánh dấu riêng |
| Thông tin | Độ trễ truy hồi và độ trễ sinh; model id; `prompt_version` |
| Ví dụ | Câu hỏi mẫu từ `assets/examples.json`, gồm ít nhất một câu không có đáp án để demo việc từ chối |

### Tab 3: Giới thiệu (tùy chọn)

Mô tả ngắn về hai hệ thống, bảng kết quả chính (đọc từ `results/tables/`), và cảnh báo: *"Câu trả lời có thể sai; hãy kiểm tra nguồn trích dẫn."*

## 5. Đặc tả từng file

| File | Thành phần chính |
|---|---|
| `backend.py` | `load_backend(cfg)`: đọc `configs/demo/demo.yaml`. `get_retriever(corpus, kind)`, `get_reader(name)`, `get_llm(name)` được **nạp lazy và cache** (chỉ nạp khi dùng lần đầu, dùng `functools.lru_cache`). `answer_extractive(context, question, model)` gọi `QAPredictor.predict`. `answer_rag(question, corpus, retriever, top_k, generator)` gọi `RAGPipeline.answer` hoặc `ReaderPipeline`, rồi định dạng nguồn để hiển thị. Tự phát hiện GPU: nếu **không có GPU** thì tắt lựa chọn LLM, chỉ giữ BM25/dense (e5-base chạy được trên CPU) cùng extractive reader, và hiện thông báo |
| `app.py` | Dựng `gr.Blocks` với các tab ở mục 4; gắn callback vào `backend`; xử lý lỗi thân thiện (ví dụ khi index chưa được dựng); tham số dòng lệnh `--config`, `--share`, `--port` |
| `assets/examples.json` | `{"viquad": [...], "quyche": [...], "extractive": [{"context", "question"}]}` |
| `configs/demo/demo.yaml` | Xem mục 6 |
| `notebooks/colab/run_demo.ipynb` | Clone repo → cài đặt → tải checkpoint và index từ HF Hub → `python app/app.py --config configs/demo/demo.yaml --share` |

## 6. Cấu hình (`configs/demo/demo.yaml`)

| Khóa | Ví dụ | Ý nghĩa |
|---|---|---|
| `corpora.viquad.corpus` / `retrievers` | `data/processed/corpus/viquad_corpus.jsonl` / `{bm25: configs/retrieval/bm25_syllable.yaml, dense: ..., hybrid: ...}` | |
| `corpora.quyche.corpus` / `retrievers` | `data/processed/corpus/quyche_corpus.jsonl` / `{bm25: configs/retrieval/bm25_quyche.yaml, dense: configs/retrieval/quyche_dense.yaml, hybrid: configs/retrieval/quyche_hybrid_60.yaml}` | Phải dùng config có `index_dir` riêng của kho quy chế; dùng chung config ViQuAD thì truy hồi ra PID ViQuAD. Chưa có index thì backend tự dựng BM25 âm tiết từ corpus |
| `readers` | `{xlmr: outputs/qa/E1.1 hoặc HF id, phobert: ...}` | |
| `llms` | `{llm: {model_id, quantization: 4bit}, llm_lora: {model_id, adapter}}` | |
| `defaults` | `{corpus: quyche, retriever: hybrid, top_k: 5, generator: llm}` | |
| `prompt_version` | `v1` | |
| `server` | `{share: false, port: 7860}` | |

## 7. Lệnh chạy dự kiến

```bash
python app/app.py --config configs/demo/demo.yaml                 # local (CPU: BM25/dense + reader)
python app/app.py --config configs/demo/demo.yaml --share         # Colab GPU, có link chia sẻ
```

## 8. Kịch bản demo khi thuyết trình (khoảng 2 phút)

1. **Tab QA:** dán một đoạn văn và hỏi, thấy span được tô sáng; hỏi tiếp một câu không có đáp án, thấy "Không có đáp án".
2. **Tab RAG, kho ViQuAD:** một câu hỏi mà hybrid lấy đúng đoạn; mở phần nguồn để chỉ `[i]`.
3. **Tab RAG, kho quy chế:** hai câu (vd. điều kiện tốt nghiệp, số tín chỉ tối đa mỗi học kỳ), chỉ ra "Điều X" trong nguồn.
4. **Câu không có trong quy chế:** mô hình trả "Không tìm thấy thông tin trong tài liệu."
5. (Nếu còn giờ) đổi bộ sinh sang extractive reader hoặc LLM + LoRA để so sánh trực tiếp.

**Chuẩn bị:** mở Colab và nạp model trước 30 phút; luôn có **video dự phòng** 2–3 phút (quay ở T4) và **chế độ CPU**.

## 9. Kiểm thử

- `tests/test_demo_backend.py` (có thể thêm): thay retriever, reader và LLM bằng bản giả, kiểm tra `answer_rag` trả đúng định dạng nguồn và `answer_extractive` xử lý ca null. Không cần test phần giao diện.

## 10. Lưu ý kỹ thuật

- Không nạp mọi model ngay khi khởi động. Nạp lazy để khởi động nhanh và tránh hết VRAM. Trên T4, LLM 4-bit cùng một reader base vừa đủ bộ nhớ.
- Link `share` của Gradio là link công khai tạm thời: không đưa dữ liệu nhạy cảm vào demo, và tắt link sau buổi thuyết trình.
- Index và checkpoint tải từ HF Hub (private, cần token), không commit vào repo.
- Có thể đưa lên Hugging Face Spaces (CPU) với chế độ BM25 + reader nếu muốn có link cố định (tùy chọn).

## 11. Definition of Done

- [ ] v0: 2 tab chạy được trên Colab với BM25 + LLM và với reader (T2).
- [ ] v1: chọn được kho, retriever, top-k và bộ sinh; hiển thị nguồn; có ví dụ; có chế độ CPU (T3).
- [ ] Bản cuối: kịch bản demo đã tập; có video dự phòng; link được ghi trong `slides/README.md` (T4).

## 12. Câu hỏi vấn đáp liên quan

Kiến trúc demo? Vì sao nạp lazy? Chế độ CPU khác GPU ở điểm nào? Nguồn trích dẫn được lấy và hiển thị như thế nào? (xem [07 §6](../07-on-tap-van-dap.md#6-tv3-llm-rag-ảo-giác-và-demo))
