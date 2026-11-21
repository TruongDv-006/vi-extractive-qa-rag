"""Dựng dữ liệu SFT cho QLoRA: `data/processed/sft/{train,val}.jsonl`.

Task: T2-TV1-07 (TV1). Logic nằm trong `viqa.lora.data`; script này chỉ đọc config, nạp dữ liệu,
dựng BM25 (TV2) trên kho đoạn **train** và nối prompt builder v1 (TV3) vào.

Cách chạy (CPU, không cần GPU):
    python scripts/lora/build_sft_data.py --config configs/lora/sft_data.yaml
    # E5.2: ép tỉ lệ câu không có đáp án, ghi ra file khác
    python scripts/lora/build_sft_data.py --config configs/lora/sft_data.yaml \
        --set data.unanswerable_ratio=0.15 --set data.train_file=data/processed/sft/train_na15.jsonl

Cần nhánh TV2/TV3 đã merge: viqa.common.{config,io,paths}, viqa.retrieval.bm25,
viqa.generation.prompts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from viqa.common.config import add_common_args, load_config, save_config  # noqa: E402
from viqa.common.io import read_jsonl, write_jsonl  # noqa: E402
from viqa.common.paths import resolve  # noqa: E402
from viqa.generation.prompts import REFUSAL_RESPONSE, build_prompt  # noqa: E402
from viqa.lora.data import (  # noqa: E402
    REFUSAL,
    build_sft_split,
    check_no_leakage,
    passages_from_records,
    split_train_for_sft,
    validate_sft_example,
)
from viqa.retrieval.bm25 import BM25Retriever  # noqa: E402


def _prompt_lengths(examples: list[dict[str, Any]]) -> dict[str, int]:
    """Độ dài (ký tự) của lượt user, để ước lượng `max_seq_len` khi huấn luyện."""
    lengths = sorted(len(e["messages"][-2]["content"]) for e in examples)
    if not lengths:
        return {}

    def pick(q: float) -> int:
        return lengths[min(len(lengths) - 1, int(q * len(lengths)))]

    return {"p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": lengths[-1]}


def main() -> None:
    # Console Windows mặc định cp1252, in tiếng Việt sẽ lỗi UnicodeEncodeError.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.dry_run:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return
    data_cfg, seed = cfg["data"], cfg["seed"]
    if REFUSAL != REFUSAL_RESPONSE:
        raise ValueError("Câu từ chối của lora.data và generation.prompts lệch nhau")

    # 1. Nguồn: chỉ train ViQuAD; qid/pid của val/test chỉ dùng để kiểm tra rò rỉ.
    records = read_jsonl(resolve(data_cfg["source"]))
    forbidden = [r for f in data_cfg["forbidden"] for r in read_jsonl(resolve(f))]
    check_no_leakage((r["qid"] for r in records), (r["qid"] for r in forbidden))
    check_no_leakage((r["pid"] for r in records), (r["pid"] for r in forbidden))
    forbidden_qids = {r["qid"] for r in forbidden}

    # 2. Tách pool SFT-train / SFT-val theo title, ngay trong split train.
    train_pool, val_pool = split_train_for_sft(records, data_cfg["val_title_ratio"], seed)

    # 3. BM25 trên kho đoạn train (không dùng index toàn kho vì có đoạn của val/test).
    passages = passages_from_records(records)
    retriever_cfg = load_config(resolve(data_cfg["retriever_config"]))
    bm25 = BM25Retriever(**retriever_cfg["bm25"])
    bm25.build(list(passages.values()))

    def retrieve(question: str, k: int) -> list[str]:
        return [hit.pid for hit in bm25.search(question, k=k)]

    def format_prompt(question: str, docs: list[dict[str, Any]]) -> list[dict[str, str]]:
        return build_prompt(
            question,
            docs,
            version=data_cfg["prompt_version"],
            mode="rag",
            few_shot=data_cfg["few_shot"],
        )

    common = {
        "unanswerable_ratio": data_cfg["unanswerable_ratio"],
        "n_distractors_min": data_cfg["n_distractors_min"],
        "n_distractors_max": data_cfg["n_distractors_max"],
        "n_candidates": data_cfg["bm25_candidates"],
        "noans_exclude_same_doc": data_cfg["noans_exclude_same_doc"],
        "prompt_version": data_cfg["prompt_version"],
        "seed": seed,
        "forbidden_qids": forbidden_qids,
    }
    all_stats: dict[str, Any] = {"n_passages_pool": len(passages)}
    for name, pool, n_key, out_key in (
        ("train", train_pool, "n_train", "train_file"),
        ("val", val_pool, "n_val", "val_file"),
    ):
        examples, stats = build_sft_split(
            pool, passages, retrieve, format_prompt, n_examples=data_cfg[n_key], **common
        )
        for example in examples:
            validate_sft_example(example)
        stats["n_pool"] = len(pool)
        stats["user_chars"] = _prompt_lengths(examples)
        write_jsonl(examples, resolve(data_cfg[out_key]))
        all_stats[name] = stats
        print(f"[{name}] {json.dumps(stats, ensure_ascii=False)}")
        if stats["shortfall"]:
            print(f"Cảnh báo: [{name}] thiếu {stats['shortfall']} mẫu so với hạn mức")

    # Đặt tên theo file train để các biến thể E5.2 không ghi đè lên nhau.
    train_path = resolve(data_cfg["train_file"])
    save_config(cfg, train_path.with_name(f"{train_path.stem}_config.yaml"))
    train_path.with_name(f"{train_path.stem}_stats.json").write_text(
        json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Đã ghi {data_cfg['train_file']}, {data_cfg['val_file']} và file stats/config")


if __name__ == "__main__":
    main()
