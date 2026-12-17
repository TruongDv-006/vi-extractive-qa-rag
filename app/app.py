"""Giao diện Web Chatbot Demo v1 bằng Gradio (ViQA-RAG).

Theo đặc tả docs/modules/08-demo-chatbot.md:
- Tab 1: Extractive QA trên văn bản dán vào, tô sáng vị trí đáp án (HighlightedText) + top-5 n-best.
- Tab 2: Chatbot RAG chọn kho (ViQuAD / Quy chế), retriever (BM25 / Dense / Hybrid), top-k,
  bộ sinh (LLM / LLM + LoRA / Extractive Reader), hiển thị bảng nguồn trích dẫn [i] và độ trễ.
- Tab 3: Giới thiệu kiến trúc hệ thống và cảnh báo an toàn.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

<<<<<<< HEAD
_APP_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _APP_DIR.parent
# Khi chạy `python app/app.py`, Python đặt thư mục app/ vào sys.path[0], nên tên `app`
# trỏ tới chính file app.py (module) thay vì package app/ → `app.backend` lỗi
# "'app' is not a package". Bỏ app/ khỏi sys.path và thêm gốc repo để import đúng package.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _APP_DIR]
for _p in (str(_ROOT_DIR / "src"), str(_ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
=======
_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
>>>>>>> f855e92500c85395a253ea5b060fe9482b3f371a

try:
    from app.backend import (  # noqa: E402
        answer_extractive,
        answer_rag,
        is_gpu_available,
        load_backend,
        load_examples,
    )
except ModuleNotFoundError:
    from backend import (  # type: ignore[no-redef]  # noqa: E402
        answer_extractive,
        answer_rag,
        is_gpu_available,
        load_backend,
        load_examples,
    )


def build_demo_ui():
    """Khởi tạo giao diện Gradio Blocks v1."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Chưa cài đặt thư viện 'gradio'. Hãy chạy lệnh: pip install gradio"
        ) from exc

    examples_data = load_examples()
    extractive_examples = [
        [item["context"], item["question"]] for item in examples_data.get("extractive", [])
    ]
    viquad_examples = [[q] for q in examples_data.get("viquad", [])]
    quyche_examples = [[q] for q in examples_data.get("quyche", [])]

    has_gpu = is_gpu_available()
    device_status = (
        "🟢 **GPU sẵn sàng** (Hỗ trợ LLM 4-bit, LoRA và Extractive Reader)"
        if has_gpu
        else "🟡 **Chế độ CPU** (Khuyến nghị BM25/Dense + Extractive Reader)"
    )

    custom_css = """
    .gradio-container { max-width: 1200px !important; margin: auto; }
    .header-box { text-align: center; margin-bottom: 20px; }
    """

    with gr.Blocks(
        title="ViQA-RAG — Demo v1 Hỏi Đáp Tiếng Việt", css=custom_css, theme=gr.themes.Soft()
    ) as demo:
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
                    "Dán đoạn văn bản ngữ cảnh và nhập câu hỏi. "
                    "Mô hình Encoder (XLM-R / PhoBERT) sẽ trích xuất đáp án và tô sáng trực tiếp trên đoạn văn."  # noqa: E501 (giu nguyen chuoi prompt/log)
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
                            choices=[
                                ("XLM-R-base (E1.1)", "xlmr_base"),
                                ("PhoBERT-base-v2 (E1.2)", "phobert_base"),
                                ("XLM-R-large (E1.3)", "xlmr_large"),
                            ],
                            value="xlmr_base",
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
                        qa_nbest = gr.Dataframe(
                            headers=["Ứng viên (N-best)", "Điểm"],
                            label="Top-5 ứng viên n-best",
                        )

                if extractive_examples:
                    gr.Examples(
                        examples=extractive_examples,
                        inputs=[qa_context, qa_question],
                        label="📌 Các ví dụ mẫu thử nghiệm nhanh:",
                    )

                def on_qa_click(ctx, q, model):
                    res = answer_extractive(ctx, q, model)
                    nbest_rows = [[item["text"], item["score"]] for item in res.get("nbest", [])]
                    return (
                        res["answer"],
                        res["highlighted"],
                        res["score"],
                        res["null_score"],
                        nbest_rows,
                    )

                qa_btn.click(
                    fn=on_qa_click,
                    inputs=[qa_context, qa_question, qa_model],
                    outputs=[qa_answer, qa_highlighted, qa_score, qa_null_score, qa_nbest],
                )

            # ==============================================================
            # TAB 2: CHATBOT RAG
            # ==============================================================
            with gr.TabItem("🤖 Tab 2: Chatbot RAG (Truy hồi & Sinh câu trả lời)"):
                gr.Markdown(
                    "Hỏi đáp trên kho tài liệu **ViQuAD Wikipedia** hoặc **Quy chế đào tạo ĐHQGHN**. "  # noqa: E501 (giu nguyen chuoi prompt/log)
                    "Hỗ trợ chuyển đổi linh hoạt retriever (BM25 / Dense / Hybrid) và bộ sinh (LLM / LoRA / Reader)."  # noqa: E501 (giu nguyen chuoi prompt/log)
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        rag_corpus = gr.Dropdown(
                            label="📁 Kho tài liệu",
                            choices=[
                                ("ViQuAD (Wikipedia tiếng Việt)", "viquad"),
                                ("Quy chế đào tạo ĐHQGHN (3626)", "quyche"),
                            ],
                            value="viquad",
                        )
                        rag_retriever = gr.Dropdown(
                            label="🔎 Công nghệ truy hồi",
                            choices=[
                                ("Hybrid RRF (BM25 + Dense)", "hybrid"),
                                ("BM25 Inverted Index", "bm25"),
                                ("Dense Embedding (me5-base)", "dense"),
                            ],
                            value="hybrid" if has_gpu else "bm25",
                        )
                        rag_top_k = gr.Slider(
                            label="Số đoạn tài liệu truy hồi (Top-k)",
                            minimum=1,
                            maximum=10,
                            value=5,
                            step=1,
                        )
                        rag_generator = gr.Dropdown(
                            label="🧠 Bộ sinh / Trích xuất",
                            choices=[
                                ("Qwen2.5-7B-Instruct (4-bit NF4)", "qwen_7b"),
                                ("Qwen2.5-3B-Instruct (fp16)", "qwen_3b"),
                                ("Qwen2.5-1.5B + LoRA (E5.1)", "qwen_lora"),
                                ("Extractive Reader: XLM-R-large (E1.3)", "reader:xlmr_large"),
                                ("Extractive Reader: XLM-R-base (E1.1)", "reader:xlmr_base"),
                            ],
                            value="qwen_7b" if has_gpu else "reader:xlmr_base",
                        )

                    with gr.Column(scale=7):
                        chatbot = gr.Chatbot(label="Hội thoại RAG", height=320)
                        rag_input = gr.Textbox(
                            label="Câu hỏi của bạn:",
                            placeholder="Nhập câu hỏi tiếng Việt...",
                            lines=2,
                        )
                        with gr.Row():
                            rag_send_btn = gr.Button("💬 Gửi câu hỏi", variant="primary")
                            rag_clear_btn = gr.Button("🗑️ Xóa hội thoại")

                        rag_latency_box = gr.Markdown("⏱️ **Độ trễ:** Chưa thực hiện")

                        with gr.Accordion(
                            "📚 Các đoạn tài liệu nguồn được truy hồi & trích dẫn", open=True
                        ):
                            rag_sources = gr.Markdown("Chưa có câu hỏi.")

                        if viquad_examples:
                            gr.Examples(
                                examples=viquad_examples,
                                inputs=[rag_input],
                                label="📌 Câu hỏi mẫu (ViQuAD):",
                            )
                        if quyche_examples:
                            gr.Examples(
                                examples=quyche_examples,
                                inputs=[rag_input],
                                label="📜 Câu hỏi mẫu (Quy chế ĐHQGHN — có câu không có trong quy chế):",  # noqa: E501 (giu nguyen chuoi prompt/log)
                            )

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

                    chat_history.append({"role": "user", "content": user_question})
                    chat_history.append({"role": "assistant", "content": res["answer"]})
                    lat = res.get("latency", {})
                    ret_ms = lat.get("retrieve", 0.0)
                    gen_ms = lat.get("generate", 0.0)
                    latency_str = (
                        f"⏱️ **Độ trễ:** Truy hồi `{ret_ms:.1f} ms` | "
                        f"Sinh/Đọc `{gen_ms:.1f} ms` | Tổng `{ret_ms + gen_ms:.1f} ms`"
                    )
                    return "", chat_history, res["sources_markdown"], latency_str

                rag_send_btn.click(
                    fn=on_rag_send,
                    inputs=[
                        rag_input,
                        chatbot,
                        rag_corpus,
                        rag_retriever,
                        rag_top_k,
                        rag_generator,
                    ],
                    outputs=[rag_input, chatbot, rag_sources, rag_latency_box],
                )
                rag_clear_btn.click(
                    fn=lambda: ([], "Chưa có câu hỏi.", "⏱️ **Độ trễ:** Đã xóa."),
                    outputs=[chatbot, rag_sources, rag_latency_box],
                )

            # ==============================================================
            # TAB 3: GIỚI THIỆU & CẢNH BÁO
            # ==============================================================
            with gr.TabItem("ℹ️ Tab 3: Giới thiệu & Kết quả"):
                gr.Markdown(
                    """
                    ### 🎯 Kiến trúc hệ thống ViQA-RAG
                    1. **Retriever:** BM25 tự cài, Dense (`multilingual-e5-base`) và Hybrid RRF.
                    2. **Reader / Generator:** Extractive Reader (XLM-R / PhoBERT) hoặc LLM (`Qwen2.5-7B-Instruct 4-bit`, LoRA).

                    ### 📊 Kết quả benchmark chính (tập test1000 / test):
                    | Thí nghiệm | Cấu hình | EM (%) | F1 (%) | Ghi chú |
                    |---|---|---:|---:|---|
                    | **E3.1** | Closed-book (Qwen2.5-7B, val smoke) | 0.50 | 5.23 | Cận dưới |
                    | **E3.2** | RAG + BM25 (Qwen2.5-7B) | 35.00 | 52.92 | Tăng 10x nhờ RAG |
                    | **E3.8** | Hybrid RRF + Reader XLM-R-large | 54.50 | 63.72 | Không sinh ảo giác ngoại sinh |

                    > ⚠️ **Cảnh báo:** Câu trả lời có thể sai hoặc chứa ảo giác; hãy luôn kiểm tra nguồn trích dẫn `[i]` kèm theo.
                    """  # noqa: E501 (giu nguyen noi dung giao dien)
                )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy ứng dụng Web Demo Gradio cho ViQA-RAG.")
    parser.add_argument(
        "--config", type=str, default="configs/demo/demo.yaml", help="Đường dẫn file cấu hình demo."
    )
    parser.add_argument("--port", type=int, default=7860, help="Cổng HTTP (mặc định 7860).")
    parser.add_argument(
        "--share", action="store_true", help="Tạo public link Gradio (dùng trên Colab/Kaggle)."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = _ROOT_DIR / cfg_path

    print(f"[Demo] Khởi động backend từ cấu hình: {cfg_path}...")
    load_backend(cfg_path)

    demo = build_demo_ui()
    print(f"[Demo] Khởi chạy Gradio trên cổng {args.port} (share={args.share})...")
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
