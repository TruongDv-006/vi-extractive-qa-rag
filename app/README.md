# app/: chatbot demo (Gradio)

Người phụ trách: **TV3**. Đặc tả: [docs/modules/08-demo-chatbot.md](../docs/modules/08-demo-chatbot.md)

Demo có 2 tab:

1. **Extractive QA**: người dùng dán đoạn văn và câu hỏi, nhận lại đoạn trả lời được tô sáng, điểm tin cậy và n-best. Nếu null score cao thì trả "không có đáp án".
2. **Chatbot RAG**: chọn kho (ViQuAD Wikipedia hoặc Quy chế đào tạo), chọn retriever (BM25 / Dense / Hybrid), top-k và bộ sinh (LLM hoặc extractive reader). Kết quả gồm câu trả lời, danh sách nguồn (tiêu đề, đoạn trích, điểm) và thời gian xử lý.

| File (dự kiến) | Vai trò | Tuần |
|---|---|---|
| `app.py` | Giao diện Gradio Blocks, đọc `configs/demo/demo.yaml` | T2 (v0), T3 (v1), T4 (bản cuối) |
| `backend.py` | Nạp lazy retriever, reader và LLM từ config, có cache; có chế độ chỉ dùng CPU (BM25 + reader) | T2–T3 |
| `assets/examples.json` | Câu hỏi mẫu cho từng kho | T3 |

Lệnh chạy dự kiến: `python app/app.py --config configs/demo/demo.yaml` (trên Colab bật `share=True`).
Luôn chuẩn bị sẵn **video dự phòng** dài 2–3 phút (task T4-TV3-02).
Kịch bản demo gồm 5 câu hỏi, cách chạy chế độ CPU (BM25 + reader) và kịch bản video: [slides/demo_script.md](../slides/demo_script.md).
