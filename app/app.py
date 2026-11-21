"""Giao diện Web Chatbot Demo bằng Gradio (ViQA-RAG).

Theo đặc tả docs/modules/08-demo-chatbot.md:
- Tab 1: Extractive QA trên văn bản dán vào, tô sáng vị trí đáp án (HighlightedText).
- Tab 2: Chatbot RAG hỏi đáp trên kho tài liệu (ViQuAD / Quy chế đào tạo), hiển thị bảng nguồn trích dẫn [i] chi tiết.
- Tab 3: Giới thiệu kiến trúc hệ thống và cảnh báo an toàn.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Đảm bảo import được module viqa từ src
_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from app.backend import (
    answer_extractive,
    answer_rag,
    is_gpu_available,
    load_backend,
)

# Mẫu câu hỏi ví dụ cho Tab 1 (Extractive QA)
EXTRACTIVE_EXAMPLES = [
    [
        "Ngô Quyền (17 tháng 4 năm 898 – 14 tháng 2 năm 944) là vị vua đầu tiên của nhà Ngô trong lịch sử Việt Nam. "
        "Năm 938, ông là người lãnh đạo nhân dân đánh bại quân Nam Hán trong trận Bạch Đằng lịch sử.",
        "Năm 938, Ngô Quyền lãnh đạo nhân dân đánh bại đội quân nào?",
    ],
    [
        "Hà Nội là thủ đô của nước Cộng hòa Xã hội chủ nghĩa Việt Nam, đồng thời là thành phố trực thuộc trung ương có diện tích "
        "lớn nhất cả nước với khoảng 3.359 km² và dân số hơn 8 triệu người (năm 2019).",
        "Diện tích của Hà Nội là bao nhiêu?",
    ],
    [
        "Văn Miếu - Quốc Tử Giám là quần thể di tích đa dạng và phong phú hàng đầu của thành phố Hà Nội, "
        "nằm ở phía nam kinh thành Thăng Long.",
        "Ai là người xây dựng Văn Miếu?",  # Câu hỏi không có đáp án trong đoạn
    ],
]


def build_demo_ui():
    """Khởi tạo giao diện Gradio Blocks."""
    try:
        import gradio as gr
    except ImportError:
        raise ImportError(
            "Chưa cài đặt thư viện 'gradio'. Hãy chạy lệnh: pip install gradio"
        )

    has_gpu = is_gpu_available()
    device_status = (
        "🟢 **GPU sẵn sàng** (Chế độ LLM 4-bit sinh câu trả lời)"
        if has_gpu
        else "🟡 **Chế độ CPU** (Khuyến nghị sử dụng BM25 + Reader)"
    )

    custom_css = """
    .gradio-container { max-width: 1200px !important; margin: auto; }
    .header-box { text-align: center; margin-bottom: 20px; }
    """

    with gr.Blocks(title="ViQA-RAG — Demo Hỏi Đáp Tiếng Việt", css=custom_css, theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            f"""
            # 🇻🇳 ViQA-RAG: Hệ Thống Hỏi Đáp Trích Xuất & RAG Tiếng Việt
            **Đề tài 10 - Học sâu** | Nhóm sinh viên: TV1 (Trường), TV2 (Hưng), TV3 (Hoan)  
            Trạng thái phần cứng: {device_status}
            """,
            elem_classes=["header-box"],
        )

        with gr.Tabs():
            # ==============================================================
            # TAB 1: EXTRACTIVE QA
            # ==============================================================
            with gr.TabItem("📖 Tab 1: Extractive QA (Hỏi đáp trích xuất)"):
                gr.Markdown(
                    "Người dùng dán đoạn văn bản ngữ cảnh và nhập câu hỏi. "
                    "Mô hình Encoder (XLM-R / PhoBERT) sẽ trích xuất chính xác vị trí đáp án và tô sáng trực tiếp trên đoạn văn."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        qa_context = gr.Textbox(
                            label="Đoạn văn bản ngữ cảnh (Context)",
                            placeholder="Dán đoạn văn bản tiếng Việt vào đây...",
                            lines=8,
                        )
                        qa_question = gr.Textbox(
                            label="Câu hỏi",
                            placeholder="Nhập câu hỏi liên quan đến đoạn văn...",
                            lines=2,
                        )
                        qa_model = gr.Dropdown(
                            label="Mô hình Extractive Reader",
                            choices=["XLM-R-base (E1.1)", "PhoBERT-base (E1.2)"],
                            value="XLM-R-base (E1.1)",
                        )
                        qa_btn = gr.Button("🔍 Trích xuất câu trả lời", variant="primary")

                    with gr.Column(scale=5):
                        qa_answer = gr.Textbox(label="Câu trả lời trích xuất", lines=2)
                        qa_highlighted = gr.HighlightedText(
                            label="Vị trí câu trả lời được tô sáng trong văn bản",
                            combine_adjacent=True,
                        )
                        with gr.Row():
                            qa_score = gr.Number(label="Điểm tin cậy (Score)", precision=4)
                            qa_null_score = gr.Number(label="Điểm No-Ans (Null Score)", precision=4)

                gr.Examples(
                    examples=EXTRACTIVE_EXAMPLES,
                    inputs=[qa_context, qa_question],
                    label="📌 Các ví dụ mẫu thử nghiệm nhanh:",
                )

                def on_qa_click(ctx, q, model):
                    res = answer_extractive(ctx, q, model)
                    return res["answer"], res["highlighted"], res["score"], res["null_score"]

                qa_btn.click(
                    fn=on_qa_click,
                    inputs=[qa_context, qa_question, qa_model],
                    outputs=[qa_answer, qa_highlighted, qa_score, qa_null_score],
                )

            # ==============================================================
            # TAB 2: CHATBOT RAG
            # ==============================================================
            with gr.TabItem("🤖 Tab 2: Chatbot RAG (Truy hồi & Sinh câu trả lời)"):
                gr.Markdown(
                    "Hỏi đáp kiến thức trên toàn bộ kho tài liệu lớn (ViQuAD Wikipedia hoặc Quy chế đào tạo ĐHQGHN). "
                    "Hệ thống tự động truy hồi các đoạn liên quan nhất và yêu cầu LLM trả lời kèm trích dẫn nguồn `[i]` minh bạch."
                )
                with gr.Row():
                    # Cột điều khiển bên trái
                    with gr.Column(scale=3):
                        rag_corpus = gr.Dropdown(
                            label="📁 Kho tài liệu",
                            choices=[
                                ("ViQuAD (Wikipedia tiếng Việt)", "viquad"),
                                ("Quy chế đào tạo ĐHQGHN", "quyche"),
                            ],
                            value="viquad",
                        )
                        rag_retriever = gr.Dropdown(
                            label="🔎 Công nghệ truy hồi",
                            choices=[
                                ("BM25 Inverted Index", "bm25"),
                                ("Dense Embedding (me5-base)", "dense"),
                            ],
                            value="bm25",
                        )
                        rag_top_k = gr.Slider(
                            label="Số đoạn tài liệu truy hồi (Top-k)",
                            minimum=1,
                            maximum=10,
                            value=5,
                            step=1,
                        )
                        rag_generator = gr.Dropdown(
                            label="🧠 Mô hình sinh (Generator)",
                            choices=[
                                ("Qwen2.5-7B-Instruct (4-bit NF4)", "qwen_7b"),
                                ("Qwen2.5-3B-Instruct (fp16)", "qwen_3b"),
                            ],
                            value="qwen_7b",
                        )

                    # Cột hội thoại & hiển thị kết quả bên phải
                    with gr.Column(scale=7):
                        chatbot = gr.Chatbot(label="Hội thoại RAG", height=320)
                        rag_input = gr.Textbox(
                            label="Câu hỏi của bạn:",
                            placeholder="Ví dụ: Ai là người lãnh đạo trận Bạch Đằng năm 938?",
                            lines=2,
                        )
                        with gr.Row():
                            rag_send_btn = gr.Button("💬 Gửi câu hỏi", variant="primary")
                            rag_clear_btn = gr.Button("🗑️ Xóa hội thoại")

                        rag_latency_box = gr.Markdown("⏱️ **Độ trễ:** Chưa thực hiện")

                        with gr.Accordion("📚 Các đoạn tài liệu nguồn được truy hồi & trích dẫn", open=True):
                            rag_sources = gr.Markdown("Chưa có câu hỏi.")

                def on_rag_send(user_question, chat_history, corpus, retriever, top_k, generator):
                    if not user_question.strip():
                        return "", chat_history, "Chưa có nguồn.", "Chưa thực hiện."

                    chat_history = chat_history or []
                    res = answer_rag(
                        question=user_question,
                        corpus_key=corpus,
                        retriever_key=retriever,
                        top_k=int(top_k),
                        generator_key=generator,
                    )

                    ans_text = res["answer"]
                    chat_history.append((user_question, ans_text))

                    lat = res.get("latency", {})
                    ret_ms = lat.get("retrieve", 0.0)
                    gen_ms = lat.get("generate", 0.0)
                    total_ms = ret_ms + gen_ms
                    latency_str = f"⏱️ **Độ trễ xử lý:** Truy hồi: `{ret_ms:.1f} ms` | Sinh câu trả lời: `{gen_ms:.1f} ms` | Tổng cộng: `{total_ms:.1f} ms`"

                    return "", chat_history, res["sources_markdown"], latency_str

                rag_send_btn.click(
                    fn=on_rag_send,
                    inputs=[rag_input, chatbot, rag_corpus, rag_retriever, rag_top_k, rag_generator],
                    outputs=[rag_input, chatbot, rag_sources, rag_latency_box],
                )

                rag_clear_btn.click(
                    fn=lambda: ([], "Chưa có câu hỏi.", "⏱️ **Độ trễ:** Đã xóa."),
                    outputs=[chatbot, rag_sources, rag_latency_box],
                )

            # ==============================================================
            # TAB 3: GIỚI THIỆU & CẢNH BÁO
            # ==============================================================
            with gr.TabItem("ℹ️ Tab 3: Giới thiệu & Kết quả thí nghiệm"):
                gr.Markdown(
                    """
                    ### 🎯 Kiến trúc hệ thống ViQA-RAG
                    Hệ thống được phát triển nhằm kết hợp sức mạnh của:
                    1. **Retriever:** Truy hồi chính xác các đoạn ngữ cảnh liên quan nhất qua BM25 hoặc Dense Embedding.
                    2. **Reader / Generator:** Trích xuất span đáp án chính xác hoặc sinh câu trả lời tự nhiên kèm chỉ dẫn nguồn `[i]`.
                    
                    ---
                    
                    ### 📊 Bảng so sánh hiệu năng các cấu hình (Tập Benchmark 1.000 câu test):
                    | Cấu hình thí nghiệm | Chế độ | Mô hình | Exact Match (EM) | F1-Score | Ghi chú |
                    |---|:---:|---|:---:|:---:|---|
                    | **E3.1** | Closed-book | Qwen2.5-7B (4-bit) | 0.50% | 5.23% | Mốc cận dưới (Lower bound) |
                    | **E3.2** | RAG tiêu chuẩn | BM25 + Qwen2.5-7B | **35.00%** | **52.92%** | Tăng vọt gấp 10 lần nhờ có RAG |
                    | **E3.5** | Oracle RAG | Đoạn chuẩn + Qwen2.5-7B | *Đang cập nhật* | *Đang cập nhật* | Mốc cận trên (Upper bound) |
                    
                    ---
                    
                    > ⚠️ **Cảnh báo an toàn (Safety Disclaimer):**  
                    > Mô hình ngôn ngữ lớn (LLM) có thể xuất hiện hiện tượng **ảo giác (hallucination)** hoặc sinh thông tin không chính xác. Người dùng luôn được khuyến nghị đối chiếu câu trả lời với các đoạn văn bản nguồn được hiển thị ở bảng trích dẫn.
                    """
                )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy ứng dụng Web Demo Gradio cho ViQA-RAG.")
    parser.add_argument("--config", type=str, default="configs/demo/demo.yaml", help="Đường dẫn file cấu hình demo.")
    parser.add_argument("--port", type=int, default=7860, help="Cổng mạng HTTP (mặc định 7860).")
    parser.add_argument("--share", action="store_true", help="Tạo public shareable URL của Gradio (hữu ích khi chạy trên Colab/Kaggle).")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = _ROOT_DIR / cfg_path

    print(f"[Demo] Đang khởi động backend từ cấu hình: {cfg_path}...")
    load_backend(cfg_path)

    demo = build_demo_ui()
    print(f"[Demo] Khởi chạy Gradio trên cổng {args.port} (share={args.share})...")
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
