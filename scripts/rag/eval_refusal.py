"""E4.3: gộp khả năng từ chối (refusal P/R/F1, false refusal rate) của các hệ thống RAG.

Task: T3-TV3-02 (E4.3). Theo docs/04 §2.3, §3 (E4) và schema docs/03 §3.10.

Với mỗi hệ thống trong config:
- Có file dự đoán cục bộ → tính lại bằng `rag_metrics.refusal_breakdown` (và `evaluate_rag`)
  rồi đối chiếu với JSON đã lưu. Lệch thì GHI LẠI lệch, không ghi đè JSON gốc.
- Chỉ có JSON đã lưu → suy ngược 4 ô đếm bằng `refusal_counts_from_metrics`.
- Không có JSON → đánh dấu `not_run`.
Thêm bảng phụ trên mẫu gán nhãn E4.1 (60 câu/điều kiện) cho E3.1 và E3.4.

Ví dụ:
    python scripts/rag/eval_refusal.py --config configs/hallucination/E4.3_refusal.yaml
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from viqa.common.config import load_config  # noqa: E402
from viqa.common.io import read_json, read_jsonl, write_json  # noqa: E402
from viqa.evaluation.hallucination import refusal_from_annotations  # noqa: E402
from viqa.evaluation.rag_metrics import (  # noqa: E402
    compare_refusal_metrics,
    evaluate_rag,
    refusal_breakdown,
    refusal_counts_from_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E4.3: gộp metric từ chối của các hệ thống RAG.")
    parser.add_argument("--config", required=True, help="File YAML, vd. E4.3_refusal.yaml.")
    parser.add_argument("--set", dest="overrides", action="append", help="Ghi đè key=value.")
    return parser.parse_args()


def _abs(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else _ROOT_DIR / p


def _rel(path: Path) -> str:
    return path.relative_to(_ROOT_DIR).as_posix() if path.is_relative_to(_ROOT_DIR) else str(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=_ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _load_qrels(path: Path | None) -> dict[str, list[str]]:
    if path is None or not path.exists():
        return {}
    return {str(r["qid"]): list(r.get("pids") or []) for r in read_jsonl(path)}


def _source(path: Path, role: str) -> dict[str, str]:
    return {"path": _rel(path), "role": role, "sha256": _sha256(path)}


def evaluate_system(
    spec: dict[str, Any],
    references: list[dict[str, Any]],
    qrels: dict[str, list[str]],
    e51_runs: dict[str, dict[str, Any]],
    sources: list[dict[str, str]],
) -> dict[str, Any]:
    """Tính (hoặc suy ngược) metric từ chối của một hệ thống và đối chiếu với số đã lưu."""
    name = str(spec["name"])
    row: dict[str, Any] = {"system": name}
    if spec.get("note"):
        row["note"] = spec["note"]
    result_path = _abs(spec.get("result"))
    pred_path = _abs(spec.get("predictions"))

    stored: dict[str, Any] = {}
    if result_path is not None and result_path.exists():
        payload = read_json(result_path)
        stored = dict(payload.get("metrics") or {})
        row["split"] = payload.get("split")
        row["description"] = payload.get("description")
        sources.append(_source(result_path, f"{name}: kết quả đã lưu"))

    if pred_path is not None and pred_path.exists():
        outputs = read_jsonl(pred_path)
        sources.append(_source(pred_path, f"{name}: dự đoán dùng để tính lại"))
        ref_qids = {str(r["qid"]) for r in references}
        missing = sum(1 for o in outputs if str(o.get("qid")) not in ref_qids)
        row.update(refusal_breakdown(outputs, references, qrels))
        row["source"] = "recomputed_from_predictions"
        row["n_predictions_without_reference"] = missing
        full = evaluate_rag(outputs, references, qrels=qrels)
        # evaluate_rag (TV3) và refusal_breakdown phải cho cùng số
        row["check_vs_evaluate_rag"] = compare_refusal_metrics(row, full)
        if stored:
            row["check_vs_stored_json"] = compare_refusal_metrics(row, stored)
        if name in e51_runs:
            row["check_vs_E5.1_summary"] = compare_refusal_metrics(row, e51_runs[name])
        return row

    if stored and {"refusal_recall", "false_refusal_rate", "n_has_ans", "n_no_ans"} <= set(stored):
        row.update(refusal_counts_from_metrics(stored))
        row["source"] = "derived_from_stored_json"
        row["predictions_available_locally"] = False
        return row

    if stored:
        row["source"] = "stored_json_without_refusal_metrics"
        row["stored_metrics"] = {
            k: stored[k]
            for k in ("refusal_rate", "n_total", "n_has_ans", "n_no_ans")
            if k in stored
        }
        return row

    row["source"] = "not_run"
    return row


def main() -> None:
    args = parse_args()
    config_path = _abs(args.config)
    assert config_path is not None
    cfg = load_config(config_path, overrides=args.overrides)

    sources: list[dict[str, str]] = []
    ref_path = _abs(cfg["references"])
    assert ref_path is not None
    references = read_jsonl(ref_path)
    sources.append(_source(ref_path, "nhãn vàng is_impossible (ViQuAD test)"))
    subset_path = _abs(cfg.get("subset_file"))
    if subset_path is not None and subset_path.exists():
        keep = {line.strip() for line in subset_path.read_text(encoding="utf-8").splitlines()}
        references = [r for r in references if str(r["qid"]) in keep]
        sources.append(_source(subset_path, "danh sách qid test1000"))
    qrels_path = _abs(cfg.get("qrels"))
    qrels = _load_qrels(qrels_path)
    if qrels_path is not None and qrels_path.exists():
        sources.append(_source(qrels_path, "qrels test, tách false refusal theo truy hồi"))

    e51_runs: dict[str, dict[str, Any]] = {}
    e51_path = _abs(cfg.get("e5_1_summary"))
    if e51_path is not None and e51_path.exists():
        e51_runs = {str(r["exp_id"]): r for r in read_json(e51_path).get("runs", [])}
        sources.append(_source(e51_path, "bảng gộp E5.1 (đối chiếu)"))

    systems = [
        evaluate_system(spec, references, qrels, e51_runs, sources) for spec in cfg["systems"]
    ]

    ann_block: dict[str, Any] = {}
    ann_path = _abs(cfg.get("annotations"))
    if ann_path is not None and ann_path.exists():
        ann_records = read_jsonl(ann_path)
        sources.append(_source(ann_path, "mẫu gán nhãn E4.1 (bảng phụ theo mẫu)"))
        ann_block = refusal_from_annotations(ann_records)

    mismatches = {
        s["system"]: {k: v["mismatches"] for k, v in s.items() if k.startswith("check_vs_")}
        for s in systems
        if any(k.startswith("check_vs_") and not v["match"] for k, v in s.items())
    }

    payload = {
        "exp_id": cfg.get("exp_id", "E4.3"),
        "module": "hallucination",
        "description": cfg.get("description", ""),
        "owner": "tv3",
        "date": datetime.date.today().isoformat(),
        "config_path": _rel(config_path),
        "config": cfg,
        "git_commit": _git_commit(),
        "hardware": "CPU (không cần GPU: chỉ đọc file dự đoán đã có)",
        "split": "test1000",
        "n_examples": len(references),
        "definition": (
            "Lớp dương = câu NoAns (is_impossible). TP: NoAns và từ chối; FP: HasAns mà từ chối; "
            "FN: NoAns mà vẫn trả lời; TN: HasAns và trả lời. Từ chối = abstained hoặc câu trả "
            "lời rỗng sau chuẩn hóa (như evaluate_rag). Metric % thang 0–100; null = không xác "
            "định (mẫu số 0), khác 0."
        ),
        "metrics": {"systems": systems, "annotation_subsample": ann_block},
        "mismatches": mismatches,
        "notes": list(cfg.get("notes") or []),
        "sources": sources,
    }
    out_path = _abs(cfg.get("output", "results/hallucination/E4.3.json"))
    assert out_path is not None
    write_json(payload, out_path)

    print(f"{'Hệ thống':<18} {'nguồn':<30} {'P':>7} {'R':>7} {'F1':>7} {'FRR':>7}")
    for s in systems:

        def fmt(key: str, row: dict[str, Any] = s) -> str:
            val = row.get(key)
            return f"{val:7.2f}" if isinstance(val, (int, float)) else f"{'—':>7}"

        print(
            f"{s['system']:<18} {s['source']:<30} {fmt('refusal_precision')} "
            f"{fmt('refusal_recall')} {fmt('refusal_f1')} {fmt('false_refusal_rate')}"
        )
    for cond, m in ann_block.items():
        print(
            f"[mẫu E4.1] {cond}: n={m['n_total']} P={m['refusal_precision']} "
            f"R={m['refusal_recall']} F1={m['refusal_f1']} FRR={m['false_refusal_rate']}"
        )
    print("Lệch so với số đã lưu:", mismatches or "không có")
    print(f"Đã ghi {_rel(out_path)}")


if __name__ == "__main__":
    main()
