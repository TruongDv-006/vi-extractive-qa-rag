"""Điều phối ablation/curve/error tuần 3 từ dữ liệu thật, không gọi encoder."""

from __future__ import annotations

import csv
import json
import random
import re
import subprocess
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from viqa.common.config import load_config
from viqa.common.io import iter_jsonl, read_json, read_jsonl, write_json
from viqa.common.paths import PROJECT_ROOT, resolve
from viqa.evaluation.retrieval_analysis import RankingStats, assert_disjoint_queries, best_trial
from viqa.text.normalize import normalize_for_match
from viqa.text.stopwords import DEFAULT_STOPWORDS

from .ablation import bm25_sweep, fusion_sweep
from .checkpoints import file_digest


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Ghi dữ liệu nhỏ UTF-8, giữ cấu trúc JSON trong ô nếu cần."""
    if not rows:
        raise ValueError("Không ghi bảng phân tích rỗng")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def result(exp_id: str, description: str, cfg: dict[str, Any], sources: list[str]) -> dict:
    """Ghi dấu vết nguồn; cache encode từ tuần 2 không được khai là inference mới."""
    return {
        "exp_id": exp_id,
        "module": "retrieval",
        "owner": "tv2",
        "date": date.today().isoformat(),
        "description": description,
        "config_path": "configs/retrieval/week3.yaml",
        "resolved_config": cfg,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True
        ).stdout.strip()
        or None,
        "git_dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True
            ).stdout.strip()
        ),
        "hardware": "CPU; cached dense runs retain week-2 encoder provenance",
        "source_sha256": {path: file_digest(resolve(path)) for path in sources},
        "implementation_sha256": {
            path: file_digest(resolve(path))
            for path in [
                "src/viqa/retrieval/ablation.py",
                "src/viqa/retrieval/hybrid.py",
                "src/viqa/evaluation/retrieval_analysis.py",
                "src/viqa/text/stopwords.py",
                "src/viqa/retrieval/week3.py",
                "src/viqa/retrieval/quyche_experiments.py",
            ]
        },
        "wandb_url": None,
    }


def curves(cfg: dict[str, Any]) -> dict[str, Any]:
    """Đường cong test của cấu hình đã chốt tuần 2; không chọn tham số từ test."""
    section = cfg["curves"]
    questions = read_jsonl(resolve(section["qrels"]))
    rows = []
    for name, path in section["runs"].items():
        stats = RankingStats()
        for question, row in zip(questions, iter_jsonl(resolve(path)), strict=True):
            if question["qid"] != row["qid"]:
                raise ValueError("Run curve không cùng tập/thứ tự qrels")
            stats.add([h["pid"] for h in row["hits"]], set(question["pids"]))
        rows.extend(
            {
                "system": name,
                "split": section["split"],
                "n_examples": stats.n,
                "k": k,
                "recall_pct": float(100 * stats.found[k - 1] / stats.n),
            }
            for k in range(1, 101)
        )
    write_csv(rows, resolve("results/tables/recall_at_k.csv"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    for name in section["runs"]:
        points = [r for r in rows if r["system"] == name]
        axis.plot([p["k"] for p in points], [p["recall_pct"] for p in points], label=name)
    axis.set(
        xlabel="k (retrieved passages)",
        ylabel="Recall@k (%)",
        xlim=(1, 100),
        title=f"ViQuAD retrieval: {section['split']} ({len(questions):,} questions)",
    )
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    figure.text(
        0.5,
        0.015,
        "Source: fixed week-2 runs; no parameter selection on test",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.035, 1, 1))
    directory = resolve("results/figures")
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / "recall_at_k.pdf")
    figure.savefig(directory / "recall_at_k.png", dpi=160)
    plt.close(figure)
    return {
        "split": section["split"],
        "n_examples": len(questions),
        "systems": list(section["runs"]),
        "parameter_selection": False,
        "source_sha256": {
            path: file_digest(resolve(path))
            for path in [section["qrels"], *section["runs"].values()]
        },
    }


def sample_errors(
    run: Any,
    qrels: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    count: int = 50,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], int]:
    """Reservoir sample 50 lỗi top-10, không lựa ví dụ thuận lợi cho kết luận."""
    rng = random.Random(seed)
    by_qid = {q["qid"]: q for q in qrels}
    by_pid = {p["pid"]: p for p in corpus}
    selected = []
    total = 0
    seen = set()
    for row in run:
        qid = row["qid"]
        if qid in seen or qid not in by_qid:
            raise ValueError("qid run lỗi không hợp lệ")
        seen.add(qid)
        gold = by_qid[qid]
        hits = row["hits"][:10]
        if set(gold["pids"]) & {h["pid"] for h in hits}:
            continue
        total += 1
        index = len(selected) if len(selected) < count else rng.randrange(total)
        if index >= count:
            continue
        top = by_pid[hits[0]["pid"]] if hits else {"pid": "", "title": "", "text": ""}
        answers = [normalize_for_match(a) for a in gold.get("answers", []) if a.strip()]
        answer_elsewhere = any(
            answer in normalize_for_match(by_pid[h["pid"]]["text"])
            for answer in answers
            for h in hits
        )
        gold_text = "\n\n".join(by_pid[p]["text"] for p in gold["pids"])
        first = normalize_for_match(top["text"]).split()
        second = normalize_for_match(gold_text).split()
        whole_token = any(
            re.search(
                r"(?<!\w)" + re.escape(answer) + r"(?!\w)",
                normalize_for_match(by_pid[h["pid"]]["text"]),
            )
            for answer in answers
            for h in hits
        )
        overlap = len(set(first) & set(second)) / max(1, len(set(first) | set(second)))
        if answer_elsewhere or overlap >= 0.55:
            category = "near_duplicate_with_answer"
            reason = (
                "Top-10 có chuỗi đáp án hoặc đoạn gần trùng; "
                "cần phân biệt gold-PID với answer recall."
            )
        elif any(c.isdigit() for c in gold["question"] + " ".join(answers)):
            category = "entity_or_number"
            reason = "Có ràng buộc số liệu/thực thể; đoạn được xếp hạng không phải gold PID."
        else:
            category = "lexical_mismatch"
            reason = "Đoạn gold và top-1 khác nội dung/diễn đạt; nhãn gợi ý cần đối chiếu nguồn."
        item = {
            "qid": qid,
            "question": gold["question"],
            "answers": json.dumps(gold.get("answers", []), ensure_ascii=False),
            "answerable": gold["answerable"],
            "gold_pids": json.dumps(gold["pids"]),
            "gold_text": gold_text,
            "top1_pid": top["pid"],
            "top1_title": top["title"],
            "top1_text": top["text"],
            "top10_pids": json.dumps([h["pid"] for h in hits]),
            "answer_in_top10": answer_elsewhere,
            "answer_whole_token_in_top10": whole_token,
            "top1_gold_token_jaccard": round(overlap, 4),
            "category": category,
            "reason": reason,
            "annotation_method": "heuristic_suggestion",
        }
        if index == len(selected):
            selected.append(item)
        else:
            selected[index] = item
    if seen != set(by_qid) or len(selected) != count:
        raise ValueError("Không đủ 50 lỗi hoặc run không bao phủ toàn bộ qrels")
    return sorted(selected, key=lambda row: row["qid"]), total


def error_analysis(cfg: dict[str, Any]) -> dict[str, Any]:
    """Xuất đủ 50 cặp nguồn; chỉ gọi source-inspected khi nhãn theo qid bao phủ đủ."""
    section = cfg["errors"]
    rows, total = sample_errors(
        iter_jsonl(resolve(section["run"])),
        read_jsonl(resolve(section["qrels"])),
        read_jsonl(resolve(cfg["corpus"])),
        seed=cfg["seed"],
    )
    labels_path = resolve(section["labels"])
    if labels_path.exists():
        labels = read_json(labels_path)
        if labels.get("source_run_sha256") != file_digest(resolve(section["run"])):
            raise ValueError("Nhãn phân tích thuộc phiên bản run khác")
        if set(labels["labels"]) != {row["qid"] for row in rows}:
            raise ValueError("Nhãn phân tích không khớp 50 qid đã lấy mẫu")
        allowed = {
            "lexical_mismatch",
            "entity_or_number",
            "near_duplicate_with_answer",
            "ambiguous_question",
            "segmentation_error",
        }
        for row in rows:
            label = labels["labels"][row["qid"]]
            if label["category"] not in allowed or not label["reason"].strip():
                raise ValueError("Nhãn lỗi thiếu loại/lý do hợp lệ")
            row.update(label)
            row["annotation_method"] = labels["annotation_method"]
    # Giữ câu hỏi/ngữ cảnh ViQuAD thật ngoài Git; bảng có commit chỉ có ID và nhãn phân tích.
    write_csv(rows, resolve("outputs/retrieval/week3/error_analysis_50_private.csv"))
    private_fields = {"question", "answers", "gold_text", "top1_text"}
    write_csv(
        [{key: value for key, value in row.items() if key not in private_fields} for row in rows],
        resolve("results/retrieval/error_analysis_50.csv"),
    )
    by_qid = {q["qid"]: q for q in read_jsonl(resolve(section["qrels"]))}
    miss_strata = Counter()
    for row in iter_jsonl(resolve(section["run"])):
        gold = by_qid[row["qid"]]
        if not set(gold["pids"]) & {h["pid"] for h in row["hits"][:10]}:
            miss_strata["HasAns" if gold["answerable"] else "NoAns"] += 1
    return {
        "split": section["split"],
        "seed": cfg["seed"],
        "n_total_misses_at_10": total,
        "n_sampled": len(rows),
        "all_misses_by_answerability": dict(miss_strata),
        "sample_by_answerability": dict(
            Counter("HasAns" if r["answerable"] else "NoAns" for r in rows)
        ),
        "interpretation": (
            "Gold-PID miss is not a relevance judgement for unrelated NoAns contexts; "
            "substring answer match is not entailment."
        ),
        "categories": dict(Counter(r["category"] for r in rows)),
        "annotation_method": rows[0]["annotation_method"],
        "csv": "results/retrieval/error_analysis_50.csv",
        "private_context_csv": "outputs/retrieval/week3/error_analysis_50_private.csv",
    }


def run_week3(cfg: dict[str, Any], phases: list[str]) -> None:
    """Chạy các bước CPU độc lập, không sửa cấu hình/tập test đã đóng băng tuần 2."""
    if cfg["sweep"]["split"] != "val":
        raise ValueError("E2.9/E2.10 chỉ được chạy trên val")
    qrels = read_jsonl(resolve(cfg["sweep"]["qrels"]))
    protected = cfg["sweep"]["protected_test_qrels"]
    assert_disjoint_queries(qrels, read_jsonl(resolve(protected)))
    if "bm25" in phases:
        section = cfg["bm25"]
        trials = bm25_sweep(
            read_jsonl(resolve(cfg["corpus"])),
            qrels,
            section["k1"],
            section["b"],
            section["tokenizer"],
        )
        record = result(
            "E2.9",
            "BM25 k1/b/stopword ablation; val only",
            cfg,
            [cfg["corpus"], cfg["sweep"]["qrels"], protected],
        )
        record.update(
            split="val",
            n_examples=len(qrels),
            trials=trials,
            selected=best_trial(trials),
            metrics=best_trial(trials)["metrics"],
            timing_note="grid shares tokenization/postings; not per-query serving latency",
        )
        record["stopword_list"] = sorted(DEFAULT_STOPWORDS)
        write_json(record, resolve("results/retrieval/E2.9.json"))
    if "fusion" in phases:
        section = cfg["fusion"]
        trials = fusion_sweep(
            qrels,
            iter_jsonl(resolve(section["bm25_run"])),
            iter_jsonl(resolve(section["dense_run"])),
            section["rrf_k"],
            section["alpha"],
            section["candidates"],
        )
        record = result(
            "E2.10",
            "Cached fusion ablation; val only",
            cfg,
            [cfg["sweep"]["qrels"], protected, section["bm25_run"], section["dense_run"]],
        )
        record.update(
            split="val",
            n_examples=len(qrels),
            trials=trials,
            selected=best_trial(trials),
            metrics=best_trial(trials)["metrics"],
            timing_note="offline replay; encoder/search latency not measured",
        )
        write_json(record, resolve("results/retrieval/E2.10.json"))
    if "curves" in phases:
        write_json(curves(cfg), resolve("results/retrieval/recall_curves.json"))
    if "errors" in phases:
        write_json(error_analysis(cfg), resolve("results/retrieval/error_analysis_summary.json"))


def main() -> None:
    """CLI tuần 3: tham số hóa phase để không chạy lại phần đã có."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval/week3.yaml")
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=["bm25", "fusion", "curves", "errors"],
        default=["bm25", "fusion", "curves", "errors"],
    )
    args = parser.parse_args()
    run_week3(load_config(resolve(args.config)), args.phases)
