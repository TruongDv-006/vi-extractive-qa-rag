"""Gộp kết quả của một sweep siêu tham số (vd. E1.7: learning rate) thành một file kết quả.

Task: T2-TV1-06 (TV1). Mỗi lần chạy trong sweep ghi `results/qa/<exp_id>.json` riêng (vd.
`E1.7-lr2e-5.json`); hàm ở đây gom chúng thành `results/qa/E1.7.json` theo schema docs/03 §3.10,
kèm bảng theo giá trị tham số và lần chạy tốt nhất.

Sweep chỉ được chọn theo **val** (docs/04: không tune trên test), nên mọi file đầu vào phải có
`split = "val"`, tức chỉ chạy `train_qa.py`, không chạy `eval_qa.py`.
"""

from __future__ import annotations

from datetime import date
from typing import Any

ROW_METRICS = ("exact", "f1", "HasAns_f1", "NoAns_exact")


def get_dotted(cfg: dict[str, Any], key: str) -> Any:
    """Lấy giá trị theo khóa dạng `a.b.c` trong config lồng nhau."""
    node: Any = cfg
    for part in key.split("."):
        node = node[part]
    return node


def merge_sweep(results: list[dict[str, Any]], sweep_id: str, param: str) -> dict[str, Any]:
    """Gộp các file kết quả (đã đọc thành dict) của một sweep theo tham số `param`.

    Trả dict gồm `runs` (mỗi lần chạy một dòng, sắp theo giá trị tham số), `best` (dòng có F1 val
    cao nhất) và `metrics` = metric của lần chạy tốt nhất, để bảng tổng hợp đọc như mọi
    file kết quả khác.
    """
    if not results:
        raise ValueError("Sweep rỗng: không có file kết quả nào")
    not_val = [r["exp_id"] for r in results if r.get("split") != "val"]
    if not_val:
        raise ValueError(f"Sweep chỉ được chọn theo val, nhưng {not_val} không phải split val")
    rows = []
    for r in results:
        value = float(get_dotted(r["config"], param))
        rows.append({
            "exp_id": r["exp_id"],
            param: value,
            **{k: r["metrics"][k] for k in ROW_METRICS},
            "null_threshold": r.get("null_threshold_used", r.get("train_null_threshold")),
            "best_epoch": r.get("best_epoch"),
            "runtime_minutes": r.get("runtime_minutes"),
            "wandb_url": r.get("wandb_url", ""),
        })
    rows.sort(key=lambda row: row[param])
    if len({row[param] for row in rows}) != len(rows):
        raise ValueError(f"Hai lần chạy có cùng giá trị {param}")
    best = max(rows, key=lambda row: row["f1"])
    best_result = next(r for r in results if r["exp_id"] == best["exp_id"])
    first = results[0]
    return {
        "exp_id": sweep_id,
        "module": "qa",
        "description": f"Sweep {param} = {[row[param] for row in rows]}",
        "owner": first.get("owner", "tv1"),
        "date": date.today().isoformat(),
        "config_path": first.get("config_path", ""),
        "git_commit": first.get("git_commit", ""),
        "split": "val",
        "n_examples": first.get("n_examples"),
        "hardware": first.get("hardware", ""),
        "param": param,
        "runs": rows,
        "best": best,
        "metrics": best_result["metrics"],
    }
