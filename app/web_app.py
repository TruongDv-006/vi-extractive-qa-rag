"""Web Server FastAPI cho giao diện ViQA & RAG Studio (Vercel Style).

Phục vụ giao diện HTML/Tailwind thiết kế từ Stitch tại `app/static/index.html`
và kết nối trực tiếp vào toàn bộ logic trong `app/backend.py`.

Cách chạy:
  - Trên máy local:  python app/web_app.py --config configs/demo/demo.yaml
  - Trên Kaggle GPU: python app/web_app.py --config configs/demo/demo.yaml --port 7860
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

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

STATIC_DIR = Path(__file__).resolve().parent / "static"

api = FastAPI(title="ViQA & RAG Studio — Nhóm 17")


class QARequest(BaseModel):
    context: str
    question: str
    model_name: str = "xlmr_large"


class RAGRequest(BaseModel):
    question: str
    corpus_key: str = "viquad"
    retriever_key: str = "hybrid"
    top_k: int = 5
    generator_key: str = "qwen_7b"


@api.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@api.get("/api/status")
def get_status() -> dict[str, Any]:
    has_gpu = is_gpu_available()
    device_label = (
        "GPU T4 sẵn sàng · Qwen2.5-7B & Hybrid"
        if has_gpu
        else "Chế độ CPU · BM25 + Reader"
    )
    return {
        "gpu_available": has_gpu,
        "device_label": device_label,
        "default_retriever": "hybrid" if has_gpu else "bm25",
        "default_generator": "qwen_7b" if has_gpu else "reader:xlmr_base",
    }


@api.get("/api/examples")
def get_examples() -> dict[str, Any]:
    examples = dict(load_examples())
    # Bổ sung 2 câu hỏi ViQuAD theo kịch bản demo lúc runtime
    # (không commit nội dung ViQuAD vào repo)
    viquad_test = _ROOT_DIR / "data/processed/viquad/test.jsonl"
    if viquad_test.exists():
        demo_qids = ("dev_uit_000586", "dev_uit_001137")
        found: dict[str, str] = {}
        with viquad_test.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                qid = row.get("qid")
                if qid in demo_qids and row.get("question"):
                    found[qid] = str(row["question"])
                    if len(found) == len(demo_qids):
                        break
        runtime_viquad = [found[qid] for qid in demo_qids if qid in found]
        if runtime_viquad:
            runtime_viquad.extend(
                [
                    "Việt Nam có bao nhiêu tỉnh thành trực thuộc trung ương?",
                    "Ai là người đầu tiên đặt chân lên Sao Hỏa?",
                ]
            )
            examples["viquad"] = runtime_viquad
    return examples


@api.post("/api/qa")
def run_qa(req: QARequest) -> dict[str, Any]:
    return answer_extractive(
        context=req.context,
        question=req.question,
        model_name=req.model_name,
    )


@api.post("/api/rag")
def run_rag(req: RAGRequest) -> dict[str, Any]:
    return answer_rag(
        question=req.question,
        corpus_key=req.corpus_key,
        retriever_key=req.retriever_key,
        top_k=req.top_k,
        generator_key=req.generator_key,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy ViQA & RAG Studio (FastAPI Vercel Style).")
    parser.add_argument(
        "--config", type=str, default="configs/demo/demo.yaml", help="Đường dẫn file cấu hình demo."
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host lắng nghe.")
    parser.add_argument("--port", type=int, default=7860, help="Cổng HTTP (mặc định 7860).")
    return parser.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = _ROOT_DIR / cfg_path

    print(f"[ViQA Studio] Khởi động backend từ cấu hình: {cfg_path}...")
    load_backend(cfg_path)
    print(f"[ViQA Studio] Mở trình duyệt tại: http://127.0.0.1:{args.port}")
    uvicorn.run(api, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
