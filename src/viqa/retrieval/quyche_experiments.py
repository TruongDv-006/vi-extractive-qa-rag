"""E6.1 theo Điều và E6.3 chunking; cấu hình retrieval cố định từ ViQuAD val."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from viqa.common.config import load_config
from viqa.common.io import iter_jsonl, read_json, read_jsonl, write_json, write_jsonl
from viqa.common.paths import PROJECT_ROOT, resolve
from viqa.data.chunking import chunk_by_structure
from viqa.data.quyche import extract_text, parse_structure
from viqa.data.quyche_qa import build_qrels
from viqa.evaluation.retrieval_analysis import evaluate_articles

from .bm25 import BM25Retriever
from .week3 import result

SYSTEM_CONFIGS = {
    "bm25": "configs/retrieval/quyche_bm25_60.yaml",
    "dense": "configs/retrieval/quyche_bge_m3_60.yaml",
    "hybrid": "configs/retrieval/quyche_hybrid_60.yaml",
}


def regulation_eval(systems: list[str], build_dense: bool = False) -> dict[str, Any]:
    """Chạy riêng được BM25 CPU; dense/hybrid dùng index BGE quy chế, không trộn kho."""

    def call(script: str, config: str, *extra: str) -> None:
        subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(resolve(f"scripts/retrieval/{script}.py")),
                "--config",
                config,
                *extra,
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )

    cfg = load_config(resolve("configs/retrieval/week3.yaml"))
    section = cfg["regulation"]
    system_configs = section["systems"]
    if not systems or any(name not in system_configs for name in systems):
        raise ValueError("System quy chế không hợp lệ")
    protocol = hashlib.sha256(
        json.dumps(
            {name: load_config(resolve(path)) for name, path in system_configs.items()},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if build_dense:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Dựng BGE quy chế cần chạy notebook GPU; local dùng --systems bm25")
        call("build_index", system_configs["dense"])
    if "bm25" in systems or "hybrid" in systems:
        call("build_index", system_configs["bm25"])
    corpus_path = section["corpus"]
    qrels_path = section["qrels"]
    corpus = read_jsonl(resolve(corpus_path))
    qrels = read_jsonl(resolve(qrels_path))
    if len(qrels) != section["expected_questions"]:
        raise ValueError(
            f"E6.1 yêu cầu bộ quy chế {section['expected_questions']} câu đã chốt "
            "(regulation.expected_questions trong configs/retrieval/week3.yaml)"
        )
    if "dense" in systems or "hybrid" in systems:
        dense_cfg = load_config(resolve(system_configs["dense"]))
        directory = resolve(dense_cfg["index_dir"])
        meta = read_json(directory / "meta.json")
        pids = read_json(directory / "pids.json")
        if (
            set(pids) != {p["pid"] for p in corpus}
            or len(pids) != len(corpus)
            or meta["model_name"] != dense_cfg["dense"]["model_name"]
            or meta["max_length"] != dense_cfg["dense"]["max_length"]
        ):
            raise ValueError("Index dense khác corpus/encoder; chạy --build-dense trên GPU")
    destination = resolve("results/retrieval/E6.1.json")
    previous = read_json(destination) if destination.exists() else {}
    record = result(
        "E6.1",
        f"Regulation retrieval by unique article; {len(qrels)}-question set",
        cfg,
        [corpus_path, qrels_path],
    )
    # Chỉ ghép partial cũ khi nguồn dữ liệu khớp; không ghép benchmark khác phiên bản.
    records = (
        previous.get("systems", {})
        if (
            previous.get("source_sha256") == record["source_sha256"]
            and previous.get("protocol_sha256") == protocol
        )
        else {}
    )
    for name in systems:
        config_path = system_configs[name]
        config = load_config(resolve(config_path))
        call("eval_retrieval", config_path, "--split", "test")
        run_path = f"outputs/retrieval/runs/{config['exp_id']}_test.jsonl"
        evaluated = evaluate_articles(iter_jsonl(resolve(run_path)), qrels, corpus)
        evaluated["config_path"] = config_path
        evaluated["passage_result"] = f"results/retrieval/{config['exp_id']}_test.json"
        passage_result = read_json(resolve(evaluated["passage_result"]))
        evaluated["encoder_devices"] = passage_result.get("encoder_devices", [])
        evaluated["retrieval_latency_ms"] = {
            "p50": passage_result["metrics"]["latency_p50_ms"],
            "p95": passage_result["metrics"]["latency_p95_ms"],
        }
        records[name] = evaluated
    complete = set(records) == set(SYSTEM_CONFIGS)
    record.update(
        protocol_sha256=protocol,
        hardware="Article aggregation on CPU; actual encoder device stored per system",
        split="quyche_test",
        n_examples=sum(q["answerable"] for q in qrels),
        n_questions_total=len(qrels),
        n_unanswerable=sum(not q["answerable"] for q in qrels),
        status="complete" if complete else "partial",
        systems=records,
        completed_systems=sorted(records),
        missing_systems=sorted(set(SYSTEM_CONFIGS) - set(records)),
        selection="BGE-M3 / weighted alpha=0.5 fixed from ViQuAD val; no tuning on quyche_test",
    )
    if complete:
        record["metrics"] = records["hybrid"]["metrics"]
        record["metrics_system"] = "hybrid"
    write_json(record, destination)
    return record


def chunk_variants(
    articles: list[dict[str, Any]], window_words: int = 200, stride: int = 100
) -> dict[str, list[dict[str, Any]]]:
    """Ba cách chia cố định; cửa sổ tối đa 200 từ gồm tiền tố Điều, stride 100."""
    if window_words <= 2 or stride <= 0 or stride > window_words - 2:
        raise ValueError("Window/stride không hợp lệ hoặc gây mất từ giữa các cửa sổ")
    whole = chunk_by_structure(articles, max_words=10**9)
    clauses = chunk_by_structure(articles, max_words=1)
    windows = []
    for passage in whole:
        words = passage["text"].split()
        prefix = f"Điều {passage['meta']['article_number']}. "
        for index, start in enumerate(range(0, len(words), stride), 1):
            body = words[start : start + window_words - 2]
            window = {
                **passage,
                "pid": f"{passage['pid']}:window-{index}",
                "text": prefix + " ".join(body),
                "meta": {**passage["meta"], "window": index},
            }
            windows.append(window)
            if start + window_words - 2 >= len(words):
                break
    return {"article": whole, "clause": clauses, "window200": windows}


def chunking_eval() -> dict[str, Any]:
    """So sánh BM25 cố định theo Điều; không chọn chunking bằng tập test."""
    base = load_config(resolve("configs/base.yaml"))
    cfg = load_config(resolve("configs/retrieval/week3.yaml"))
    chunk_cfg = cfg["chunking"]
    names = base["data"]["quyche"]["files"]
    articles = []
    sources = []
    for name in names:
        path = f"data/raw/quyche/{name}"
        sources.append(path)
        document_id = Path(name).stem.lower().replace("_", "-")
        articles.extend(parse_structure(extract_text(resolve(path)), document_id))
    questions_path = "data/manual/quyche_qa_test.jsonl"
    questions = read_jsonl(resolve(questions_path))
    records = {}
    for name, corpus in chunk_variants(
        articles, chunk_cfg["window_words"], chunk_cfg["stride"]
    ).items():
        qrels = build_qrels(questions, corpus)
        retriever = BM25Retriever(**chunk_cfg["bm25"])
        retriever.build(corpus)
        run = [
            {"qid": q["qid"], "hits": [h.__dict__ for h in retriever.search(q["question"], 100)]}
            for q in qrels
        ]
        directory = resolve(f"outputs/retrieval/week3/chunking/{name}")
        write_jsonl(corpus, directory / "corpus.jsonl")
        write_jsonl(run, directory / "run.jsonl")
        records[name] = {
            **evaluate_articles(run, qrels, corpus),
            "n_chunks": len(corpus),
            "max_words": max(len(p["text"].split()) for p in corpus),
        }
    record = result(
        "E6.3",
        "BM25 chunking comparison: article/clause/window200",
        cfg,
        [*sources, questions_path],
    )
    record.update(
        split="quyche_test",
        n_examples=sum(q["answerable"] for q in questions),
        n_questions_total=len(questions),
        status="complete",
        hardware="CPU BM25; no neural encoder in chunking comparison",
        variants=records,
        selection_performed=False,
        protocol=(
            "unique article ranking; answerable-only; "
            "fixed BM25 from chunking.bm25; no test selection"
        ),
    )
    write_json(record, resolve("results/retrieval/E6.3.json"))
    return record


def main() -> None:
    """CLI E6.1/E6.3."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--systems", nargs="+", choices=list(SYSTEM_CONFIGS), default=list(SYSTEM_CONFIGS)
    )
    parser.add_argument("--build-dense", action="store_true")
    parser.add_argument("--chunking", action="store_true")
    args = parser.parse_args()
    if args.chunking:
        print(chunking_eval()["variants"])
    else:
        report = regulation_eval(args.systems, args.build_dense)
        print("E6.1:", report["status"], "missing:", report["missing_systems"])
