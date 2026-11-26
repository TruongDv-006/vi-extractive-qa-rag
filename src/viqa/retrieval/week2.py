"""Điều phối E2.4–E2.8; chỉ dùng val để chọn dense và alpha."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

from viqa.common.config import load_config, save_config
from viqa.common.io import read_json, write_json
from viqa.common.paths import PROJECT_ROOT, resolve

DENSE_CONFIGS = ["dense_me5_base", "dense_bge_m3", "dense_vi_biencoder"]


def select_best(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Chọn Recall@10 rồi MRR@10; từ chối kết quả test để tránh rò rỉ."""
    if not results or any(row.get("split") != "val" for row in results):
        raise ValueError("Chỉ được chọn cấu hình từ kết quả val không rỗng")
    return max(results, key=lambda row: (row["metrics"]["recall@10"], row["metrics"]["mrr@10"]))


def run_week2(dense_configs: list[str] | None = None, build_dense: bool = True) -> None:
    """Chạy trên Kaggle/Colab; giữ index và kết quả để thành viên tải về."""
    dense_configs = dense_configs or DENSE_CONFIGS

    def call(script: str, config: str, *args: str) -> None:
        subprocess.run(
            [
                sys.executable,
                str(resolve(f"scripts/retrieval/{script}.py")),
                "--config",
                config,
                *args,
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )

    def evaluate(config: str, split: str) -> dict[str, Any]:
        call("eval_retrieval", config, "--split", split)
        exp_id = load_config(resolve(config))["exp_id"]
        suffix = "" if split == "val" else "_test"
        return read_json(resolve(f"results/retrieval/{exp_id}{suffix}.json"))

    # Index BM25 cùng corpus; không dùng index cũ từ kho khác.
    bm25 = "configs/retrieval/bm25_word.yaml"
    call("build_index", bm25)
    dense_results = []
    for name in dense_configs:
        config = f"configs/retrieval/{name}.yaml"
        if build_dense:
            call("build_index", config)
        result = evaluate(config, "val")
        dense_results.append(result)
    best_dense = select_best(dense_results)
    dense_config = best_dense["config_path"]
    generated = resolve("outputs/retrieval/selected_configs")
    generated.mkdir(parents=True, exist_ok=True)
    selections: dict[str, Any] = {
        "selection_split": "val",
        "metric": ["recall@10", "mrr@10"],
        "dense": dense_config,
        "dense_candidates": [r["exp_id"] for r in dense_results],
    }
    # Chốt dense trước; so sánh alpha trên val, test chỉ chạy cấu hình đã chọn.
    for method in ("rrf", "weighted"):
        trials = []
        for alpha in [0.5] if method == "rrf" else [0.3, 0.5, 0.7]:
            cfg = load_config(resolve(f"configs/retrieval/hybrid_{method}.yaml"))
            cfg["hybrid"]["components"] = [bm25, dense_config]
            cfg["hybrid"]["alpha"] = alpha
            base_id = cfg["exp_id"]
            cfg["exp_id"] = f"{base_id}_alpha{alpha}" if method == "weighted" else base_id
            config_path = generated / f"{cfg['exp_id']}.yaml"
            save_config(cfg, config_path)
            trials.append(evaluate(str(config_path), "val"))
        best = select_best(trials)
        selected_cfg = load_config(best["config_path"])
        selected_cfg["exp_id"] = "E2.7" if method == "rrf" else "E2.8"
        selected_path = generated / f"hybrid_{method}.yaml"
        save_config(selected_cfg, selected_path)
        selections[method] = {
            "config_path": str(selected_path.relative_to(PROJECT_ROOT)),
            "alpha": selected_cfg["hybrid"]["alpha"],
            "val_metrics": best["metrics"],
        }
        evaluate(str(selected_path), "val")
        evaluate(str(selected_path), "test")
    for name in dense_configs:
        evaluate(f"configs/retrieval/{name}.yaml", "test")
    write_json(selections, resolve("results/retrieval/week2_selection.json"))


def main() -> None:
    """Điểm gọi cho CLI tuần 2."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", nargs="+", choices=DENSE_CONFIGS, default=DENSE_CONFIGS)
    parser.add_argument("--skip-dense", action="store_true", help="Dùng index dense đã dựng")
    args = parser.parse_args()
    run_week2(args.dense, build_dense=not args.skip_dense)
