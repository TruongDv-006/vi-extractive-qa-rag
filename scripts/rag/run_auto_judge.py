"""E4.2: chạy bộ chấm tự động (NLI hoặc LLM-judge) trên mẫu gán nhãn E4.1 và đo độ khớp.

Task: T3-TV3-02 (E4.2). Theo docs/04 §2.4, §8 bước 6 và schema docs/03 §3.10.

- Tập tune = 50 mẫu chung (`is_shared = true`): chỉ ở đây mới chọn ngưỡng NLI / cách ghép
  premise (NLI) hoặc cách gộp mức "mot_phan" (LLM).
- Tập held-out = các mẫu còn lại (70): báo cáo κ chính. Bảng "all" (120) chỉ để tham khảo.
- Ghi `results/hallucination/E4.2.json`; nếu file đã có thì chỉ thay khối `judges.<method>`,
  giữ nguyên kết quả của phương pháp kia (NLI chạy CPU, LLM chạy Kaggle).
- Điểm/đầu ra từng mẫu (có văn bản ViQuAD) ghi vào `cache_dir` trong outputs/ (không commit).

Ví dụ:
    python scripts/rag/run_auto_judge.py --config configs/hallucination/E4.2_nli.yaml
    python scripts/rag/run_auto_judge.py --config configs/hallucination/E4.2_llm.yaml \
        --set judge.model_id=Qwen/Qwen2.5-14B-Instruct
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from viqa.common.config import load_config  # noqa: E402
from viqa.common.io import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from viqa.evaluation.hallucination import (  # noqa: E402
    LLM_JUDGE_PROMPT_VERSION,
    judge_agreement_report,
    labels_from_llm_levels,
    labels_from_scores,
    llm_judge_levels,
    nli_entailment_scores,
    tune_threshold,
)

HUMAN_LABEL_NOTE = (
    "Nhãn tay = đa số của 3 annotator trên 50 mẫu chung (TV2, TV3 là người; TV1 là LLM "
    "Claude Opus 5.5 gán theo quyết định của TV1, docs/04 §8), và 1 annotator trên 70 mẫu còn "
    "lại (một phần trong đó do LLM gán ở batch TV1). Vì vậy 'nhãn tay' ở đây là '2 người + 1 "
    "LLM' trên tập tune, không phải 3 người. LLM gán nhãn (Claude) khác các bộ chấm tự động ở "
    "đây (mDeBERTa NLI, Qwen judge)."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E4.2: bộ chấm ảo giác tự động so với nhãn tay.")
    parser.add_argument("--config", required=True, help="E4.2_nli.yaml hoặc E4.2_llm.yaml.")
    parser.add_argument("--set", dest="overrides", action="append", help="Ghi đè key=value.")
    parser.add_argument(
        "--limit", type=int, default=0, help="Chỉ chấm N mẫu đầu (chạy thử); 0 = tất cả."
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Bỏ qua điểm đã lưu trong cache_dir, chấm lại."
    )
    return parser.parse_args()


def _abs(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _ROOT_DIR / p


def _rel(path: Path) -> str:
    return path.relative_to(_ROOT_DIR).as_posix() if path.is_relative_to(_ROOT_DIR) else str(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=_ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _hardware() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"GPU {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}"
    except ImportError:
        pass
    return f"CPU ({platform.processor() or platform.machine()})"


def _split_report(records: list[dict[str, Any]], tune_ids: set[str]) -> dict[str, Any]:
    tune = [r for r in records if r["sample_id"] in tune_ids]
    held = [r for r in records if r["sample_id"] not in tune_ids]
    return {
        "tune_shared": judge_agreement_report(tune),
        "heldout": judge_agreement_report(held),
        "all": judge_agreement_report(records),
    }


def _cached(path: Path, key: dict[str, Any], use_cache: bool) -> list[dict[str, Any]] | None:
    """Đọc cache từng mẫu nếu khóa (model, cấu hình) trùng; ngược lại trả None."""
    if not use_cache or not path.exists():
        return None
    rows = read_jsonl(path)
    if rows and all(r.get("cache_key") == key for r in rows):
        return rows
    return None


def run_nli(
    cfg: dict[str, Any], samples: list[dict[str, Any]], tune_ids: set[str], use_cache: bool
) -> dict[str, Any]:
    """Chấm NLI với từng cách ghép premise, chọn ngưỡng và premise trên tập tune."""
    ncfg = cfg["nli"]
    cache_dir = _abs(cfg["cache_dir"])
    tune_samples = [s for s in samples if s["sample_id"] in tune_ids]
    variants: dict[str, Any] = {}
    for mode in ncfg["premise_modes"]:
        key = {
            "model_id": ncfg["model_id"],
            "revision": ncfg.get("revision"),
            "premise": mode,
            "max_length": ncfg["max_length"],
        }
        cache_path = cache_dir / f"nli_{mode}_scores.jsonl"
        rows = _cached(cache_path, key, use_cache)
        if rows is not None and [r["sample_id"] for r in rows] == [s["sample_id"] for s in samples]:
            scores = [r["score"] for r in rows]
            seconds = None
        else:
            t0 = time.time()
            scores = nli_entailment_scores(
                samples,
                model_id=ncfg["model_id"],
                premise=mode,
                max_length=int(ncfg["max_length"]),
                batch_size=int(ncfg["batch_size"]),
                revision=ncfg.get("revision"),
            )
            seconds = round(time.time() - t0, 1)
            write_jsonl(
                [
                    {"sample_id": s["sample_id"], "score": sc, "cache_key": key}
                    for s, sc in zip(samples, scores, strict=True)
                ],
                cache_path,
            )
        tune_scores = [
            sc for s, sc in zip(samples, scores, strict=True) if s["sample_id"] in tune_ids
        ]
        tuned = tune_threshold(tune_samples, tune_scores, ncfg.get("thresholds"))
        records = labels_from_scores(samples, scores, tuned["threshold"], method="nli")
        write_jsonl(records, cache_dir / f"nli_{mode}_records.jsonl")
        variants[mode] = {
            "threshold": tuned["threshold"],
            "tune_curve": tuned["curve"],
            "runtime_seconds": seconds,
            "splits": _split_report(records, tune_ids),
        }
        print(
            f"[NLI {mode}] ngưỡng={tuned['threshold']} κ_tune={tuned['cohen_kappa']} "
            f"κ_heldout={variants[mode]['splits']['heldout']['all']['cohen_kappa']}"
        )

    # Chọn cách ghép premise theo κ trên tập tune; hòa thì theo thứ tự trong config
    selected = max(
        ncfg["premise_modes"],
        key=lambda m: (
            variants[m]["splits"]["tune_shared"]["all"]["cohen_kappa"],
            -ncfg["premise_modes"].index(m),
        ),
    )
    return {
        "method": "nli",
        "model_id": ncfg["model_id"],
        "revision": ncfg.get("revision"),
        "hypothesis": "Câu hỏi: <q> Trả lời: <a>",
        "selected_premise": selected,
        "threshold": variants[selected]["threshold"],
        "selection_rule": "premise và ngưỡng chọn theo Cohen κ 3 lớp cao nhất trên 50 mẫu chung",
        "variants": variants,
    }


def run_llm(
    cfg: dict[str, Any], samples: list[dict[str, Any]], tune_ids: set[str], use_cache: bool
) -> dict[str, Any]:
    """Gọi LLM-judge (rubric 3 mức), chọn cách gộp "mot_phan" trên tập tune."""
    jcfg = cfg["judge"]
    cache_dir = _abs(cfg["cache_dir"])
    key = {
        "model_id": jcfg["model_id"],
        "quantization": jcfg.get("quantization", "4bit"),
        "prompt_version": LLM_JUDGE_PROMPT_VERSION,
    }
    cache_path = cache_dir / "llm_levels.jsonl"
    rows = _cached(cache_path, key, use_cache)
    seconds = None
    if rows is not None and [r["sample_id"] for r in rows] == [s["sample_id"] for s in samples]:
        levels = [{"level": r["level"], "raw": r["raw"]} for r in rows]
    else:
        from viqa.generation.llm import LLMGenerator

        generator = LLMGenerator(
            model_id=jcfg["model_id"],
            quantization=jcfg.get("quantization", "4bit"),
            gen_cfg={"max_new_tokens": int(jcfg.get("max_new_tokens", 16)), "do_sample": False},
        )
        t0 = time.time()
        levels = llm_judge_levels(samples, generator, batch_size=int(jcfg.get("batch_size", 4)))
        seconds = round(time.time() - t0, 1)
        write_jsonl(
            [
                {"sample_id": s["sample_id"], **lv, "cache_key": key}
                for s, lv in zip(samples, levels, strict=True)
            ],
            cache_path,
        )

    variants: dict[str, Any] = {}
    for partial_as in ("khong_can_cu", "co_can_cu"):
        records = labels_from_llm_levels(samples, levels, partial_as=partial_as)
        write_jsonl(records, cache_dir / f"llm_partial_as_{partial_as}_records.jsonl")
        variants[partial_as] = {"splits": _split_report(records, tune_ids)}
    selected = max(
        ("khong_can_cu", "co_can_cu"),
        key=lambda p: (
            variants[p]["splits"]["tune_shared"]["all"]["cohen_kappa"],
            p == "khong_can_cu",
        ),
    )
    judged = [lv for lv in levels if lv.get("raw") is not None]
    level_counts = {
        str(lv["level"]): sum(1 for x in judged if x["level"] == lv["level"]) for lv in judged
    }
    same_as_generator = jcfg["model_id"] in (jcfg.get("generator_model_ids") or [])
    return {
        "method": "llm",
        "model_id": jcfg["model_id"],
        "quantization": jcfg.get("quantization", "4bit"),
        "prompt_version": LLM_JUDGE_PROMPT_VERSION,
        "decoding": "greedy (do_sample=False)",
        "rubric": ["co_can_cu", "mot_phan", "khong_can_cu"],
        "selected_partial_as": selected,
        "selection_rule": "gộp 'mot_phan' về lớp cho Cohen κ cao nhất trên 50 mẫu chung",
        "n_model_judged": len(judged),
        "level_counts": level_counts,
        "n_unparsed": sum(1 for x in judged if x["level"] is None),
        "runtime_seconds": seconds,
        "same_model_as_generator": same_as_generator,
        "bias_caveat": (
            "Judge trùng model với bộ sinh E3.1/E3.4 (Qwen2.5-7B-Instruct): có thể thiên lệch "
            "theo hướng chấm câu của chính mình là có căn cứ (docs/04 §8)."
            if same_as_generator
            else "Judge khác model bộ sinh; vẫn có thể thiên lệch nếu cùng họ Qwen."
        ),
        "variants": variants,
    }


def main() -> None:
    args = parse_args()
    config_path = _abs(args.config)
    cfg = load_config(config_path, overrides=args.overrides)
    method = cfg["method"]

    ann_path = _abs(cfg["annotations"])
    samples = read_jsonl(ann_path)
    if args.limit:
        samples = samples[: args.limit]
    tune_ids = {s["sample_id"] for s in samples if s.get("is_shared")}
    if not tune_ids:
        raise ValueError("Không có mẫu chung (is_shared) để tune ngưỡng.")

    if method == "nli":
        judge = run_nli(cfg, samples, tune_ids, use_cache=not args.no_cache)
        sel = judge["variants"][judge["selected_premise"]]
    elif method == "llm":
        judge = run_llm(cfg, samples, tune_ids, use_cache=not args.no_cache)
        sel = judge["variants"][judge["selected_partial_as"]]
    else:
        raise ValueError(f"method không hợp lệ: {method!r}")
    judge.update(
        {
            "date": datetime.date.today().isoformat(),
            "git_commit": _git_commit(),
            "hardware": _hardware(),
            "config_path": _rel(config_path),
            "config": cfg,
        }
    )

    out_path = _abs(cfg["output"])
    if args.limit:
        out_path = out_path.with_name(out_path.stem + f"_smoke{args.limit}.json")
    payload: dict[str, Any] = read_json(out_path) if out_path.exists() else {}
    judges = dict(payload.get("judges") or {})
    judges[method] = judge
    headline = {}
    for m, j in judges.items():
        splits = j["variants"][j.get("selected_premise") or j.get("selected_partial_as")]["splits"]
        headline[m] = {
            "heldout_kappa": splits["heldout"]["all"]["cohen_kappa"],
            "heldout_accuracy": splits["heldout"]["all"]["accuracy"],
            "heldout_model_judged_kappa": splits["heldout"]["model_judged"]["cohen_kappa"],
            "heldout_model_judged_accuracy": splits["heldout"]["model_judged"]["accuracy"],
            "tune_kappa": splits["tune_shared"]["all"]["cohen_kappa"],
            "all_kappa": splits["all"]["all"]["cohen_kappa"],
        }
    n_tune = len(tune_ids)
    payload.update(
        {
            "exp_id": cfg.get("exp_id", "E4.2"),
            "module": "hallucination",
            "description": (
                "Bộ chấm ảo giác tự động (NLI, LLM-judge) so với nhãn tay E4.1, 3 lớp gộp "
                "co_can_cu / khong_can_cu / tu_choi"
            ),
            "owner": "tv3",
            "date": datetime.date.today().isoformat(),
            "split": "E4.1 annotations: tune = 50 mẫu chung, heldout = phần còn lại",
            "n_examples": len(samples),
            "split_sizes": {"tune_shared": n_tune, "heldout": len(samples) - n_tune},
            "label_mapping": {
                "coarse": {
                    "dung_co_can_cu": "co_can_cu",
                    "dung_khong_can_cu": "khong_can_cu",
                    "sai_bia": "khong_can_cu",
                    "sai_mau_thuan": "khong_can_cu",
                    "tu_choi_dung": "tu_choi",
                    "tu_choi_sai": "tu_choi",
                },
                "rules": (
                    "Không qua mô hình: câu từ chối (is_refusal) → tu_choi; ngữ cảnh rỗng "
                    "(closed-book E3.1) → khong_can_cu. Các mẫu này được tách ở 'model_judged' "
                    "vì gần như luôn khớp nhãn tay và làm κ toàn bộ cao lên."
                ),
            },
            "human_labels": HUMAN_LABEL_NOTE,
            "usable_for_extrapolation_rule": "chỉ suy rộng ra test1000 nếu κ heldout ≥ 0,4",
            "metrics": headline,
            "judges": judges,
            "sources": [{"path": _rel(ann_path), "sha256": _sha256(ann_path)}],
        }
    )
    write_json(payload, out_path)
    print(f"[{method}] chọn: κ tune={sel['splits']['tune_shared']['all']['cohen_kappa']}")
    for split in ("heldout", "all"):
        rep = sel["splits"][split]
        print(
            f"  {split}: n={rep['all']['n_compared']} acc={rep['all']['accuracy']} "
            f"κ={rep['all']['cohen_kappa']} | do mô hình chấm n={rep['model_judged']['n_compared']}"
            f" acc={rep['model_judged']['accuracy']} κ={rep['model_judged']['cohen_kappa']}"
        )
    print(f"Đã ghi {_rel(out_path)}")


if __name__ == "__main__":
    main()
