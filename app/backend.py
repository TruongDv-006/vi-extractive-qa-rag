"""Backend xử lý cho Chatbot Demo v1 (Gradio).

Theo đặc tả docs/modules/08-demo-chatbot.md §5:
- Nạp lazy và cache các thành phần: retriever (BM25/Dense/Hybrid), reader (QAPredictor),
  LLM generator (Qwen2.5 / LoRA).
- Tự động nhận diện GPU/CPU: trên CPU ưu tiên BM25/Dense + Extractive Reader.
- Hỗ trợ 2 chế độ chính:
  1. Extractive QA: dùng QAPredictor (hoặc fallback offline nếu chưa có checkpoint),
     tô sáng span kết quả (HighlightedText) và trả bảng top-5 n-best.
  2. Chatbot RAG: truy hồi từ kho ViQuAD hoặc Quy chế đào tạo, sinh bằng LLM hoặc
     Extractive Reader (ReaderPipeline), kèm bảng nguồn trích dẫn [i] và độ trễ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Đảm bảo import được module viqa từ src
_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from viqa.common.config import load_config  # noqa: E402
from viqa.common.io import read_jsonl  # noqa: E402
from viqa.generation.llm import LLMGenerator  # noqa: E402
from viqa.rag.pipeline import RAGPipeline  # noqa: E402
from viqa.rag.reader_pipeline import ReaderPipeline  # noqa: E402
from viqa.retrieval.bm25 import BM25Retriever  # noqa: E402
from viqa.retrieval.factory import build_retriever  # noqa: E402

# Cache lazy toàn cục
_CONFIG: dict[str, Any] = {}
_RETRIEVER_CACHE: dict[str, Any] = {}
_GENERATOR_CACHE: dict[str, Any] = {}
_READER_CACHE: dict[str, Any] = {}
_CORPUS_CACHE: dict[str, dict[str, dict[str, Any]]] = {}


def load_backend(config_path_or_dict: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Khởi tạo cấu hình cho backend demo."""
    global _CONFIG
    if isinstance(config_path_or_dict, dict):
        _CONFIG = config_path_or_dict
    else:
        path = Path(config_path_or_dict)
        if not path.is_absolute():
            path = _ROOT_DIR / path
        _CONFIG = load_config(path)
    return _CONFIG


def load_examples(examples_path: str | Path | None = None) -> dict[str, Any]:
    """Nạp câu hỏi mẫu từ app/assets/examples.json."""
    path = Path(examples_path) if examples_path else (_ROOT_DIR / "app/assets/examples.json")
    if not path.is_absolute():
        path = _ROOT_DIR / path
    if not path.exists():
        return {"extractive": [], "viquad": [], "quyche": []}
    return json.loads(path.read_text(encoding="utf-8"))


def is_gpu_available() -> bool:
    """Kiểm tra môi trường hiện tại có GPU CUDA hay không."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def get_corpus(corpus_key: str = "viquad") -> dict[str, dict[str, Any]]:
    """Nạp và cache kho ngữ cảnh (corpus) theo khóa (viquad / quyche)."""
    if corpus_key in _CORPUS_CACHE:
        return _CORPUS_CACHE[corpus_key]

    corp_cfg = _CONFIG.get("corpora", {}).get(corpus_key, {})
    corpus_file = corp_cfg.get("corpus", f"data/processed/corpus/{corpus_key}_corpus.jsonl")
    path = Path(corpus_file)
    if not path.is_absolute():
        path = _ROOT_DIR / path

    # Fallback sang mẫu nhỏ nếu file full chưa có (chỉ với viquad)
    if not path.exists():
        if corpus_key == "viquad":
            sample_path = _ROOT_DIR / "data/samples/viquad_sample.jsonl"
            if sample_path.exists():
                records = read_jsonl(sample_path)
                c_map = {r["pid"]: r for r in records if "pid" in r}
                _CORPUS_CACHE[corpus_key] = c_map
                return c_map
        return {}

    records = read_jsonl(path)
    c_map = {r["pid"]: r for r in records if "pid" in r}
    _CORPUS_CACHE[corpus_key] = c_map
    return c_map


def get_retriever(corpus_key: str = "viquad", retriever_key: str = "bm25") -> Any:
    """Nạp lazy và cache retriever (BM25 / Dense / Hybrid)."""
    cache_key = f"{corpus_key}_{retriever_key}"
    if cache_key in _RETRIEVER_CACHE:
        return _RETRIEVER_CACHE[cache_key]

    corp_cfg = _CONFIG.get("corpora", {}).get(corpus_key, {})
    ret_configs = corp_cfg.get("retrievers", {})
    cfg_path_str = ret_configs.get(retriever_key)

    if cfg_path_str:
        cfg_p = Path(cfg_path_str)
        if not cfg_p.is_absolute():
            cfg_p = _ROOT_DIR / cfg_p
        if cfg_p.exists():
            r_cfg = load_config(cfg_p)
            try:
                retriever = build_retriever(r_cfg)
                _RETRIEVER_CACHE[cache_key] = retriever
                return retriever
            except (FileNotFoundError, ValueError):
                pass

    # Fallback dựng BM25 on-the-fly từ corpus nếu index chưa dựng
    corpus_map = get_corpus(corpus_key)
    if corpus_map:
        bm25 = BM25Retriever(k1=1.5, b=0.75, tokenizer="syllable", stopwords=False)
        bm25.build(list(corpus_map.values()))
        _RETRIEVER_CACHE[cache_key] = bm25
        return bm25

    raise RuntimeError(
        f"Chưa có dữ liệu hoặc index cho kho '{corpus_key}' ({retriever_key}). "
        "Hãy chạy script dựng corpus và build_index.py trước."
    )


def get_reader(reader_key: str = "xlmr_base") -> Any | None:
    """Nạp lazy và cache QAPredictor của TV1; trả về None nếu chưa có checkpoint."""
    if reader_key in _READER_CACHE:
        return _READER_CACHE[reader_key]

    readers_cfg = _CONFIG.get("readers", {})
    r_cfg = readers_cfg.get(reader_key)
    if not r_cfg:
        return None

    ckpt = r_cfg.get("checkpoint", "")
    ckpt_path = Path(ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = _ROOT_DIR / ckpt_path

    # Nếu trỏ tới thư mục local mà chưa tồn tại → chưa có checkpoint để nạp
    if not ckpt_path.exists() and "/" not in ckpt:
        return None
    if ckpt.startswith("outputs/") and not ckpt_path.exists():
        return None

    from viqa.qa.predictor import QAPredictor, load_null_threshold_from_results

    null_thresh = None
    res_json = r_cfg.get("results_json")
    if res_json:
        res_p = Path(res_json)
        if not res_p.is_absolute():
            res_p = _ROOT_DIR / res_p
        if res_p.exists():
            null_thresh = load_null_threshold_from_results(res_p)

    target = str(ckpt_path if ckpt_path.exists() else ckpt)
    predictor = QAPredictor.from_pretrained(
        target,
        model_type=r_cfg.get("model_type"),
        null_threshold=null_thresh,
    )
    _READER_CACHE[reader_key] = predictor
    return predictor


def get_llm(generator_key: str = "qwen_7b") -> Any:
    """Nạp lazy và cache mô hình LLM."""
    if generator_key in _GENERATOR_CACHE:
        return _GENERATOR_CACHE[generator_key]

    gen_cfg = _CONFIG.get("llms", {}).get(generator_key, {})
    model_id = gen_cfg.get("model_id", "Qwen/Qwen2.5-7B-Instruct")
    quantization = gen_cfg.get("quantization", "4bit" if is_gpu_available() else "none")
    adapter = gen_cfg.get("adapter")
    if adapter and str(adapter).startswith("outputs/"):
        adapter_p = _ROOT_DIR / str(adapter)
        adapter = str(adapter_p) if adapter_p.exists() else None

    generator = LLMGenerator(
        model_id=model_id,
        quantization=quantization,
        adapter=adapter,
        gen_cfg={"max_new_tokens": 128},
    )
    _GENERATOR_CACHE[generator_key] = generator
    return generator


def _build_highlighted_spans(
    context: str, start_char: int | None, end_char: int | None
) -> list[tuple[str, str | None]]:
    if start_char is None or end_char is None or start_char < 0 or end_char <= start_char:
        return [(context, None)]
    spans: list[tuple[str, str | None]] = []
    if start_char > 0:
        spans.append((context[:start_char], None))
    spans.append((context[start_char:end_char], "Đáp án"))
    if end_char < len(context):
        spans.append((context[end_char:], None))
    return spans


def answer_extractive(
    context: str,
    question: str,
    model_name: str = "xlmr_base",
) -> dict[str, Any]:
    """Trả lời câu hỏi từ đoạn văn dán vào (Tab 1: Extractive QA)."""
    clean_context = context.strip()
    clean_question = question.strip()

    if not clean_context or not clean_question:
        return {
            "answer": "Vui lòng nhập đầy đủ đoạn văn và câu hỏi.",
            "score": 0.0,
            "null_score": 0.0,
            "is_null": True,
            "highlighted": [(clean_context or "Chưa có đoạn văn", None)],
            "nbest": [],
        }

    # 1. Dùng QAPredictor thật nếu đã nạp được checkpoint
    reader = get_reader(model_name)
    if reader is not None:
        pred = reader.predict(clean_question, clean_context)
        is_null = bool(pred.get("is_null", False))
        score = float(pred.get("score") or 0.0)
        null_score = float(pred.get("null_score") or 0.0)
        cands = [
            {"text": c.get("text", ""), "score": round(float(c.get("score", 0.0)), 4)}
            for c in (pred.get("candidates") or [])[:5]
        ]
        if is_null:
            return {
                "answer": "Không có đáp án trong đoạn văn.",
                "score": round(score, 4),
                "null_score": round(null_score, 4),
                "is_null": True,
                "highlighted": [(clean_context, None)],
                "nbest": cands,
            }
        highlighted = _build_highlighted_spans(
            clean_context, pred.get("start_char"), pred.get("end_char")
        )
        return {
            "answer": pred.get("text", ""),
            "score": round(score, 4),
            "null_score": round(null_score, 4),
            "is_null": False,
            "highlighted": highlighted,
            "nbest": cands,
        }

    # 2. Fallback offline nhẹ khi chưa tải checkpoint
    words = [w for w in clean_question.lower().replace("?", "").split() if len(w) > 3]
    best_span = ""
    start_char = -1
    end_char = -1
    lower_ctx = clean_context.lower()

    for w in words:
        if w in lower_ctx:
            idx = lower_ctx.find(w)
            s_start = max(0, clean_context.rfind(".", 0, idx) + 1)
            s_end = clean_context.find(".", idx)
            if s_end == -1:
                s_end = len(clean_context)
            candidate = clean_context[s_start:s_end].strip()
            if candidate and len(candidate) < 160:
                best_span = candidate
                start_char = clean_context.find(best_span)
                end_char = start_char + len(best_span)
                break

    if not best_span:
        return {
            "answer": "Không có đáp án trong đoạn văn (chế độ fallback offline).",
            "score": 0.0,
            "null_score": 1.0,
            "is_null": True,
            "highlighted": [(clean_context, None)],
            "nbest": [],
        }

    return {
        "answer": best_span,
        "score": 0.85,
        "null_score": -2.45,
        "is_null": False,
        "highlighted": _build_highlighted_spans(clean_context, start_char, end_char),
        "nbest": [{"text": best_span, "score": 0.85}],
    }


def _format_sources_markdown(
    result: dict[str, Any],
    corpus_map: dict[str, dict[str, Any]],
) -> str:
    sources_lines: list[str] = [
        "| Thứ tự | Đoạn (PID) | Tiêu đề | Điểm | Trích dẫn? | Đoạn trích |",
        "|:---:|:---:|---|:---:|:---:|---|",
    ]
    cited_set = set(result.get("cited_pids") or [])
    for idx, hit in enumerate(result.get("retrieved", []), start=1):
        pid = hit.get("pid", "")
        p_obj = corpus_map.get(pid, {})
        title = p_obj.get("title", "") or "Tài liệu"
        text = (p_obj.get("text") or "")[:180].replace("\n", " ") + "..."
        score = float(hit.get("score", 0.0))
        is_cited = "✅ **Được trích dẫn**" if pid in cited_set else "—"
        sources_lines.append(f"| [{idx}] | `{pid}` | {title} | {score:.3f} | {is_cited} | {text} |")
    return "\n".join(sources_lines)


def answer_rag(
    question: str,
    corpus_key: str = "viquad",
    retriever_key: str = "bm25",
    top_k: int = 5,
    generator_key: str = "qwen_7b",
) -> dict[str, Any]:
    """Trả lời câu hỏi theo luồng RAG hoặc Extractive Reader (Tab 2: Chatbot RAG)."""
    clean_q = question.strip()
    if not clean_q:
        return {
            "answer": "Vui lòng nhập câu hỏi.",
            "abstained": False,
            "sources_markdown": "Chưa có nguồn tài liệu.",
            "latency": {"retrieve": 0.0, "generate": 0.0},
            "cited_pids": [],
        }

    try:
        corpus_map = get_corpus(corpus_key)
        retriever = get_retriever(corpus_key, retriever_key)
    except RuntimeError as err:
        return {
            "answer": f"⚠️ {err}",
            "abstained": True,
            "sources_markdown": "Chưa nạp được kho tài liệu hoặc index.",
            "latency": {"retrieve": 0.0, "generate": 0.0},
            "cited_pids": [],
        }

    # Chế độ Extractive Reader (dùng ReaderPipeline của TV1)
    if generator_key.startswith("reader:"):
        reader_key = generator_key.split(":", 1)[1]
        reader = get_reader(reader_key)
        if reader is None:
            return {
                "answer": f"⚠️ Chưa tìm thấy checkpoint cho reader `{reader_key}`.",
                "abstained": True,
                "sources_markdown": "Chưa nạp được reader checkpoint.",
                "latency": {"retrieve": 0.0, "generate": 0.0},
                "cited_pids": [],
            }
        pipeline = ReaderPipeline(
            retriever=retriever,
            qa_predictor=reader,
            corpus=corpus_map,
            top_k=top_k,
            reader_name=reader_key,
            retriever_name=retriever_key,
        )
        result = pipeline.answer(clean_q)
    else:
        # Chế độ LLM (kiểm tra an toàn nếu chạy trên CPU mà chưa mock)
        if generator_key not in _GENERATOR_CACHE and not is_gpu_available():
            gen_cfg = _CONFIG.get("llms", {}).get(generator_key, {})
            if gen_cfg.get("quantization") == "4bit":
                return {
                    "answer": (
                        "⚠️ Chế độ CPU không hỗ trợ lượng tử hóa 4-bit (bitsandbytes). "
                        "Hãy chọn **Extractive Reader** hoặc chạy trên Colab/Kaggle GPU."
                    ),
                    "abstained": True,
                    "sources_markdown": "Chưa chạy sinh câu trả lời trên CPU.",
                    "latency": {"retrieve": 0.0, "generate": 0.0},
                    "cited_pids": [],
                }
        generator = get_llm(generator_key)
        rag_pipeline = RAGPipeline(
            retriever=retriever,
            generator=generator,
            prompt_version=_CONFIG.get("prompt_version", "v1"),
            top_k=top_k,
            mode="rag",
            corpus=corpus_map,
            retriever_name=retriever_key,
        )
        result = rag_pipeline.answer(clean_q)

    sources_md = _format_sources_markdown(result, corpus_map)
    cited_set = set(result.get("cited_pids") or [])
    sources_list: list[dict[str, Any]] = []
    for idx, hit in enumerate(result.get("retrieved", []), start=1):
        pid = hit.get("pid", "")
        p_obj = corpus_map.get(pid, {})
        sources_list.append(
            {
                "rank": idx,
                "pid": pid,
                "title": p_obj.get("title", "") or "Tài liệu",
                "score": round(float(hit.get("score", 0.0)), 4),
                "cited": pid in cited_set,
                "text": (p_obj.get("text") or "").strip(),
            }
        )

    ans_text = result["answer"]
    if result["abstained"]:
        ans_text = "⚠️ **Mô hình từ chối:** Không tìm thấy thông tin phù hợp trong các đoạn tài liệu được cung cấp."  # noqa: E501 (giu nguyen chuoi prompt/log)

    return {
        "answer": ans_text,
        "abstained": result["abstained"],
        "sources_markdown": sources_md,
        "sources": sources_list,
        "latency": result["latency_ms"],
        "cited_pids": result.get("cited_pids", []),
    }
