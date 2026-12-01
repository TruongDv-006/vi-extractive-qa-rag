"""Gộp kết quả của một sweep siêu tham số (vd. E1.7: learning rate) thành một file kết quả.

Task: T2-TV1-06, T3-TV1-03 (TV1). Mỗi lần chạy trong sweep ghi `results/qa/<exp_id>.json` riêng
(vd. `E1.7-lr2e-5.json`); hàm ở đây gom chúng thành `results/qa/E1.7.json` theo schema docs/03
§3.10, kèm bảng theo giá trị tham số và lần chạy tốt nhất.

Sweep có thể theo một tham số (E1.7: `train.learning_rate`), theo lưới nhiều tham số (E1.5:
`preprocess.max_length` × `preprocess.doc_stride`) hoặc theo tham số dạng chuỗi (E1.6:
`preprocess.segmenter` ∈ {vncorenlp, syllable}).

Sweep chỉ được chọn theo **val** (docs/04: không tune trên test), nên mọi file đầu vào phải có
`split = "val"`, tức chỉ chạy `train_qa.py`, không chạy `eval_qa.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

ROW_METRICS = ("exact", "f1", "HasAns_f1", "NoAns_exact")


def get_dotted(cfg: dict[str, Any], key: str) -> Any:
    """Lấy giá trị theo khóa dạng `a.b.c` trong config lồng nhau."""
    node: Any = cfg
    for part in key.split("."):
        node = node[part]
    return node


def param_value(value: Any) -> int | float | str:
    """Chuẩn hóa giá trị tham số để sắp xếp và so trùng.

    Số giữ nguyên (int vẫn là int, vd. max_length 384). Chuỗi số được đổi sang số vì PyYAML đọc
    "2e-5" (không có dấu chấm) thành chuỗi. Chuỗi khác (vd. segmenter "syllable") giữ nguyên.
    """
    if isinstance(value, bool):
        raise ValueError(f"Tham số sweep kiểu bool chưa được hỗ trợ: {value!r}")
    if isinstance(value, int | float):
        return value
    text = str(value)
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def merge_sweep(
    results: list[dict[str, Any]], sweep_id: str, param: str | Sequence[str]
) -> dict[str, Any]:
    """Gộp các file kết quả (đã đọc thành dict) của một sweep theo một hoặc nhiều tham số.

    `param` là một khóa (vd. `train.learning_rate`) hoặc danh sách khóa cho sweep dạng lưới (vd.
    `["preprocess.max_length", "preprocess.doc_stride"]`). Mỗi dòng của `runs` có một cột cho mỗi
    khóa; các dòng được sắp theo bộ giá trị tham số. Hai lần chạy trùng toàn bộ bộ giá trị là lỗi.

    Trả dict gồm `runs`, `best` (dòng có F1 val cao nhất) và `metrics` = metric của lần chạy tốt
    nhất, để bảng tổng hợp đọc như mọi file kết quả khác. Trường `param` giữ dạng chuỗi khi chỉ có
    một tham số (như E1.7 cũ) và là danh sách khi có nhiều tham số.
    """
    params = [param] if isinstance(param, str) else list(param)
    if not params:
        raise ValueError("Cần ít nhất một tham số sweep")
    if not results:
        raise ValueError("Sweep rỗng: không có file kết quả nào")
    not_val = [r["exp_id"] for r in results if r.get("split") != "val"]
    if not_val:
        raise ValueError(f"Sweep chỉ được chọn theo val, nhưng {not_val} không phải split val")
    rows = []
    for r in results:
        rows.append({
            "exp_id": r["exp_id"],
            **{p: param_value(get_dotted(r["config"], p)) for p in params},
            **{k: r["metrics"][k] for k in ROW_METRICS},
            "null_threshold": r.get("null_threshold_used", r.get("train_null_threshold")),
            "best_epoch": r.get("best_epoch"),
            "runtime_minutes": r.get("runtime_minutes"),
            "wandb_url": r.get("wandb_url", ""),
        })

    def key_of(row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(row[p] for p in params)

    keys = [key_of(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Hai lần chạy có cùng giá trị {', '.join(params)}")
    rows.sort(key=key_of)
    best = max(rows, key=lambda row: row["f1"])
    best_result = next(r for r in results if r["exp_id"] == best["exp_id"])
    first = results[0]
    values = [key_of(row) if len(params) > 1 else row[params[0]] for row in rows]
    return {
        "exp_id": sweep_id,
        "module": "qa",
        "description": f"Sweep {' × '.join(params)} = {values}",
        "owner": first.get("owner", "tv1"),
        "date": date.today().isoformat(),
        "config_path": first.get("config_path", ""),
        "git_commit": first.get("git_commit", ""),
        "split": "val",
        "n_examples": first.get("n_examples"),
        "hardware": first.get("hardware", ""),
        "param": params[0] if len(params) == 1 else params,
        "runs": rows,
        "best": best,
        "metrics": best_result["metrics"],
    }
