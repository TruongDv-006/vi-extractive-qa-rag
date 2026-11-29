"""Đánh giá retriever BM25/dense/hybrid và ghi run/metric theo schema dự án."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from viqa.common.config import add_common_args, load_config  # noqa: E402
from viqa.common.io import append_jsonl, iter_jsonl, read_jsonl, write_json  # noqa: E402
from viqa.common.paths import resolve  # noqa: E402
from viqa.evaluation.retrieval_metrics import evaluate  # noqa: E402
from viqa.retrieval.checkpoints import file_digest, resume_count  # noqa: E402
from viqa.retrieval.factory import build_retriever  # noqa: E402


def encoder_devices(retriever: Any) -> list[str]:
    """Ghi thiết bị encode thực của từng component sau warmup."""
    if hasattr(retriever, "components"):
        return [d for c in retriever.components for d in encoder_devices(c)]
    encoder = getattr(retriever, "encoder", None)
    return [str(encoder.device)] if encoder is not None and hasattr(encoder, "device") else []


def index_digests(cfg: dict[str, Any]) -> list[str]:
    """Nhận diện index/component để không dùng lại run từ index cũ."""
    if cfg["retriever"]["type"] == "hybrid":
        return [
            digest
            for path in cfg["hybrid"]["components"]
            for digest in index_digests(load_config(resolve(path)))
        ]
    directory = resolve(cfg["index_dir"])
    names = (
        ["bm25.json"]
        if cfg["retriever"]["type"] == "bm25"
        else ["index.faiss", "pids.json", "meta.json"]
    )
    return [file_digest(directory / name) for name in names]


def metadata(path: Path) -> dict[str, Any]:
    """Metadata ghi dở không được coi là checkpoint hoàn tất."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.dry_run:
        print(cfg)
        return
    corpus = read_jsonl(resolve(cfg["corpus"]))
    qrels_path = cfg.get("qrels_test", cfg["qrels"]) if args.split == "test" else cfg["qrels"]
    qrels = read_jsonl(resolve(qrels_path))
    cfg["index_dir"] = str(resolve(cfg["index_dir"]))
    exp_id = cfg["exp_id"]
    result_name = exp_id if args.split == "val" else f"{exp_id}_{args.split}"
    result_path = resolve(f"results/retrieval/{result_name}.json")
    run_path = resolve(f"outputs/retrieval/runs/{exp_id}_{args.split}.jsonl")
    partial = run_path.with_suffix(".partial.jsonl")
    state_path = run_path.with_suffix(".resume.json")
    signature = hashlib.sha256(
        json.dumps(
            {
                "config": cfg,
                "split": args.split,
                "k": args.k,
                "qrels": file_digest(resolve(qrels_path)),
                "corpus": file_digest(resolve(cfg["corpus"])),
                "indexes": index_digests(cfg),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    previous_result = metadata(result_path)
    answerable_count = sum(bool(row.get("answerable", row.get("answers"))) for row in qrels)
    gold_count = sum(bool(row["pids"]) for row in qrels)
    if previous_result.get("run_fingerprint") == signature and run_path.exists():
        # Sửa metadata bản cũ: ViQuAD NoAns vẫn có gold passage.
        previous_result["n_answerable"] = answerable_count
        previous_result["n_queries_with_gold_pids"] = gold_count
        write_json(previous_result, result_path)
        print(f"Dùng kết quả đã hoàn tất: {result_path}")
        return
    state = metadata(state_path)
    if state.get("signature") != signature:
        partial.unlink(missing_ok=True)
        state = {"signature": signature}
        write_json(state, state_path)
    elif state.get("rows_complete") and not partial.exists() and run_path.exists():
        run_path.replace(partial)
    start_index = resume_count(partial, qrels)
    retriever = build_retriever(cfg)
    # Không cộng thời gian khởi tạo model vào độ trễ truy vấn.
    if start_index < len(qrels):
        retriever.search(qrels[start_index]["question"], k=args.k)
    name = cfg["retriever"].get("name", "bm25")
    print(f"Retrieval checkpoint: {start_index}/{len(qrels)} câu", flush=True)
    for position, qrel in enumerate(qrels[start_index:], start=start_index + 1):
        started = time.perf_counter()
        hits = retriever.search(qrel["question"], k=args.k)
        append_jsonl(
            [
                {
                    "qid": qrel["qid"],
                    "hits": [hit.__dict__ for hit in hits],
                    "retriever": name,
                    "timing": dict(getattr(retriever, "last_timing", {})),
                    "latency_ms": (time.perf_counter() - started) * 1000,
                }
            ],
            partial,
        )
        if position % 100 == 0:
            print(f"Retrieval checkpoint: {position}/{len(qrels)} câu", flush=True)
    if not partial.exists():
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.touch()
    metrics = evaluate(iter_jsonl(partial), qrels, cfg["eval"]["ks"], corpus=corpus)
    from statistics import median

    from viqa.evaluation.retrieval_metrics import _percentile

    for phase in ("encode_ms", "search_ms"):
        values = [row["timing"][phase] for row in iter_jsonl(partial) if phase in row["timing"]]
        if values:
            metrics[f"{phase}_p50"] = round(median(values), 3)
            metrics[f"{phase}_p95"] = round(_percentile(values, 0.95), 3)
    result = {
        "exp_id": exp_id,
        "module": "retrieval",
        "run_fingerprint": signature,
        "description": name,
        "owner": "tv2",
        "date": date.today().isoformat(),
        "config_path": args.config,
        "split": args.split,
        "n_examples": len(qrels),
        "n_answerable": answerable_count,
        "n_queries_with_gold_pids": gold_count,
        "hardware": platform.processor() or platform.machine(),
        "encoder_devices": encoder_devices(retriever),
        "search_device": "CPU (FAISS IndexFlatIP/BM25)",
        "warmup_queries": min(1, len(qrels)),
        "resolved_config": cfg,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, capture_output=True, text=True
        ).stdout.strip()
        or None,
        "git_dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=_ROOT, capture_output=True, text=True
            ).stdout.strip()
        ),
        "wandb_url": cfg.get("wandb", {}).get("run_url"),
        "metrics": metrics,
    }
    write_json({"signature": signature, "rows_complete": True}, state_path)
    partial.replace(run_path)
    write_json(result, result_path)
    state_path.unlink(missing_ok=True)
    print(metrics)


if __name__ == "__main__":
    main()
