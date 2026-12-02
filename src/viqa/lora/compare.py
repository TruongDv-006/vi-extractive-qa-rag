"""Gộp các lần đánh giá base và LoRA thành bảng so sánh E5.1 (T3-TV1-02).

Đầu vào là các file `results/lora/E5.1-{base,lora}-{hybrid,oracle}.json` (do eval_rag ghi) và
`E5.1_train.json` (do train_lora ghi). Đầu ra `results/lora/E5.1.json` có một dòng cho mỗi lần
chạy và chênh lệch LoRA − base theo từng chế độ, để không phải chép số bằng tay vào báo cáo.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

COMPARE_METRICS = (
    "exact", "f1", "contain", "has_ans_f1", "no_ans_exact", "refusal_precision",
    "refusal_recall", "refusal_f1", "false_refusal_rate", "citation_acc", "latency_total_ms",
)
MODES = ("hybrid", "oracle")


def compare_base_lora(
    runs: Mapping[str, Mapping[str, Any]],
    train: Mapping[str, Any],
    metrics: Sequence[str] = COMPARE_METRICS,
) -> dict[str, Any]:
    """Bảng base so với LoRA.

    `runs` ánh xạ tên `"{base|lora}-{hybrid|oracle}"` sang file kết quả đã đọc. Mọi lần chạy phải
    cùng số câu (cùng test1000) thì so sánh mới công bằng. `delta[mode][metric]` = LoRA − base,
    làm tròn 2 chữ số. Lưu ý với `false_refusal_rate` và `latency_total_ms`, giá trị **thấp** mới
    tốt, nên delta dương là xấu đi.
    """
    expected = {f"{m}-{mode}" for m in ("base", "lora") for mode in MODES}
    missing = sorted(expected - set(runs))
    if missing:
        raise ValueError(f"Thiếu lần chạy: {missing}")
    sizes = {name: r.get("n_examples") for name, r in runs.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"Các lần chạy khác số câu, không so sánh được: {sizes}")
    rows = [
        {"run": name, "exp_id": runs[name].get("exp_id", ""),
         **{k: runs[name]["metrics"].get(k) for k in metrics}}
        for name in sorted(expected, key=lambda n: (MODES.index(n.split("-")[1]), n))
    ]
    delta = {
        mode: {
            k: round(runs[f"lora-{mode}"]["metrics"][k] - runs[f"base-{mode}"]["metrics"][k], 2)
            for k in metrics
            if k in runs[f"lora-{mode}"]["metrics"] and k in runs[f"base-{mode}"]["metrics"]
        }
        for mode in MODES
    }
    lora_hybrid = runs["lora-hybrid"]
    return {
        "exp_id": "E5.1",
        "module": "lora",
        "description": "Base Qwen2.5-1.5B-Instruct so với + adapter QLoRA, hybrid và oracle",
        "owner": "tv1",
        "date": date.today().isoformat(),
        "split": lora_hybrid.get("split", "test"),
        "n_examples": sizes["lora-hybrid"],
        "metrics": dict(lora_hybrid["metrics"]),  # dòng chính cho bảng tổng hợp: LoRA, hybrid
        "runs": rows,
        "delta_lora_minus_base": delta,
        "train": {k: train.get(k) for k in (
            "train_loss", "best_eval_loss", "global_steps", "runtime_minutes", "hub_repo",
            "wandb_url", "git_commit", "hardware", "library_versions", "prompt_version",
            "few_shot")},
    }
