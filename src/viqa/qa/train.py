"""Huấn luyện và đánh giá Extractive QA (XLM-R) bằng vòng lặp PyTorch tự viết.

Task: T1-TV1-07 (bản tối thiểu cho smoke E1.0; T2-TV1-01 mở rộng cho E1.1),
T2-TV1-02 (n-best, tune ngưỡng null τ trên val, `run_eval` cho test).
Đặc tả: docs/modules/03-extractive-qa.md §5.4, §5.5, §5.7.

Vì sao tự viết vòng lặp thay vì HF `Trainer`?
    Smoke chỉ cần các bước cơ bản, và vòng lặp tự viết dễ giải thích khi vấn đáp: forward →
    loss → backward (có GradScaler cho fp16) → cộng dồn gradient → bước optimizer → scheduler.
    Không phụ thuộc `datasets` và tránh khác biệt API của `Trainer` giữa transformers 4.x/5.x.

Luồng `run(cfg)`:
    đọc split → (lấy `train_fraction` câu hỏi) → tiền xử lý → mỗi epoch: train → dự đoán val
    → n-best → tune τ trên val (nếu `auto`) → EM/F1 → giữ checkpoint F1 tốt nhất (kèm τ)
    → ghi dự đoán và file kết quả.

Luồng `run_eval(cfg, split="test")`:
    nạp checkpoint → dự đoán val, tune lại τ → dự đoán test, áp NGUYÊN τ đó → EM/F1 test (kèm CI 95%
    bootstrap) → cập nhật `results/qa/<exp_id>.json`. Không tune gì trên test.

Đọc JSONL và đặt seed dùng `viqa.common` (TV2).
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from viqa.common.io import read_jsonl
from viqa.common.seed import set_seed
from viqa.evaluation.qa_metrics import evaluate, per_example_scores
from viqa.evaluation.stats import bootstrap_ci
from viqa.qa import phobert_align, preprocess
from viqa.qa.model import SpanQAModel
from viqa.qa.postprocess import (
    apply_null_threshold,
    collect_nbest,
    nbest_records,
    tune_null_threshold,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
THRESHOLD_FILE = "null_threshold.json"  # τ đã tune trên val, lưu cạnh checkpoint


# ---------------------------------------------------------------- tiện ích
def _git_commit() -> str:
    """Hash commit hiện tại (rỗng nếu không lấy được), ghi vào file kết quả."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
        )
        return out.stdout.strip()
    except OSError:
        return ""


def _resolve(path: str | Path) -> Path:
    """Đường dẫn tương đối trong config được hiểu là tương đối với gốc repo."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


# ---------------------------------------------------------------- dữ liệu
def subsample(records: list[dict], fraction: float, seed: int) -> list[dict]:
    """Lấy ngẫu nhiên `fraction` số câu hỏi (seed cố định); fraction ≥ 1 thì giữ nguyên."""
    if fraction >= 1.0:
        return records
    k = max(1, round(len(records) * fraction))
    idx = sorted(random.Random(seed).sample(range(len(records)), k))  # giữ thứ tự gốc
    return [records[i] for i in idx]


def make_train_loader(
    features: dict[str, list], batch_size: int, seed: int
) -> DataLoader:
    """DataLoader xáo trộn (seed cố định) trên các feature huấn luyện."""
    tensors = [
        torch.tensor(features[k], dtype=torch.long)
        for k in ("input_ids", "attention_mask", "start_positions", "end_positions")
    ]
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True, generator=gen)


# ---------------------------------------------------------------- huấn luyện
def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW; không áp weight decay cho bias và LayerNorm (quy ước của BERT)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name
        (no_decay if is_no_decay else decay).append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr)


def train_one_epoch(
    model: SpanQAModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_fp16: bool,
    grad_accum: int = 1,
    max_grad_norm: float = 1.0,
    log_every: int = 50,
    log_fn: Any = None,
) -> float:
    """Một epoch huấn luyện; trả loss trung bình. Cập nhật trọng số sau mỗi `grad_accum` batch."""
    model.train()
    total, n_batches = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, start=1):
        input_ids, attn, start_pos, end_pos = (t.to(device) for t in batch)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            loss = model(input_ids, attn, start_pos, end_pos)["loss"]
        # Chia cho grad_accum để gradient cộng dồn bằng gradient trung bình của batch lớn.
        scaler.scale(loss / grad_accum).backward()
        total += loss.item()
        n_batches += 1

        if step % grad_accum == 0 or step == len(loader):
            scaler.unscale_(optimizer)  # bỏ hệ số scale trước khi cắt gradient
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if log_fn is not None and step % log_every == 0:
            log_fn({"train/loss": loss.item(), "train/lr": scheduler.get_last_lr()[0]})
            print(f"  step {step}/{len(loader)}  loss={loss.item():.4f}", flush=True)
    return total / max(n_batches, 1)


@torch.no_grad()
def predict_logits(
    model: SpanQAModel,
    features: dict[str, list],
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Chạy model trên các feature đánh giá; trả start/end logits (float32, numpy)."""
    model.eval()
    ids = torch.tensor(features["input_ids"], dtype=torch.long)
    attn = torch.tensor(features["attention_mask"], dtype=torch.long)
    starts, ends = [], []
    for i in range(0, len(ids), batch_size):
        b_ids, b_attn = ids[i : i + batch_size].to(device), attn[i : i + batch_size].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            out = model(b_ids, b_attn)
        starts.append(out["start_logits"].float().cpu().numpy())
        ends.append(out["end_logits"].float().cpu().numpy())
    return np.concatenate(starts), np.concatenate(ends)


def predict_nbest(
    model: SpanQAModel,
    records: list[dict],
    features: dict[str, list],
    cfg: dict[str, Any],
    device: torch.device,
    use_fp16: bool,
) -> dict[str, dict[str, Any]]:
    """Chạy model trên feature của `records` rồi gom n-best (chưa áp ngưỡng τ)."""
    post = cfg.get("postprocess", {})
    s_log, e_log = predict_logits(model, features, int(cfg["train"].get("eval_batch_size", 64)),
                                  device, use_fp16)
    return collect_nbest(records, features, s_log, e_log, n_best=int(post.get("n_best", 20)),
                         max_answer_tokens=int(post.get("max_answer_tokens", 30)))


def score_with_threshold(
    nbest: dict[str, dict[str, Any]], records: list[dict], null_threshold: Any
) -> tuple[float, dict[str, str], dict[str, float], dict[str, Any]]:
    """Chọn τ, áp τ và chấm điểm trên `records`. CHỈ gọi với val khi `null_threshold="auto"`.

    `null_threshold` là `"auto"`/None (tune τ cho F1 lớn nhất trên chính `records`) hoặc một số
    cố định. Trả `(tau, predictions, null_odds, metrics)`; `metrics` gồm EM/F1 ở τ đã chọn
    cùng `best_*` (điểm tốt nhất có thể và τ tương ứng) để đối chiếu.
    """
    best = tune_null_threshold(nbest, records)
    if null_threshold in (None, "auto"):
        tau = float(best["best_f1_thresh"])
    else:
        tau = float(null_threshold)
    preds, null_odds = apply_null_threshold(nbest, tau)
    return tau, preds, null_odds, {**evaluate(preds, records), **best}


def bootstrap_ci95(
    predictions: dict[str, str], records: list[dict], n: int = 1000, seed: int = 42
) -> dict[str, list[float]]:
    """Khoảng tin cậy 95% (bootstrap percentile theo câu hỏi) cho EM/F1 tổng, thang 0–100.

    EM/F1 tổng là trung bình điểm từng câu, nên lấy mẫu lại có hoàn lại các câu hỏi rồi tính
    lại trung bình là hợp lệ (`viqa.evaluation.stats.bootstrap_ci`). τ được giữ cố định (đã
    tune trên val), nên CI chỉ phản ánh biến thiên do mẫu đánh giá, không gồm biến thiên do
    chọn τ hay do seed huấn luyện. Trả `{"exact": [thấp, cao], "f1": [thấp, cao]}`.
    """
    per_ex = per_example_scores(predictions, records)
    ci: dict[str, list[float]] = {}
    for name in ("exact", "f1"):
        low, high = bootstrap_ci([s[name] for s in per_ex.values()], n=n, seed=seed)
        ci[name] = [round(100.0 * low, 2), round(100.0 * high, 2)]
    return ci


# ---------------------------------------------------------------- điều phối
def run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Huấn luyện + đánh giá trên val theo config; ghi outputs/ và results/. Trả dict kết quả."""
    t0 = time.time()
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    dcfg, tcfg = cfg["data"], cfg["train"]
    post = cfg.get("postprocess", {})
    device = _device()
    use_fp16 = bool(tcfg.get("fp16", True)) and device.type == "cuda"  # fp16 chỉ trên GPU
    out_dir = _resolve(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Dữ liệu
    train_recs = subsample(read_jsonl(_resolve(dcfg["train"])), dcfg.get("train_fraction", 1.0),
                           seed)
    val_recs = read_jsonl(_resolve(dcfg["val"]))
    if dcfg.get("val_limit"):  # chỉ dùng khi chạy thử nhanh / test
        val_recs = val_recs[: int(dcfg["val_limit"])]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer", cfg["model"]["name"]))
    prep_train, prep_eval = make_featurizers(cfg, tokenizer)
    train_feats = prep_train(train_recs)
    val_feats = prep_eval(val_recs)
    print(f"train: {len(train_recs)} câu → {len(train_feats['input_ids'])} feature | "
          f"val: {len(val_recs)} câu → {len(val_feats['input_ids'])} feature | device={device}",
          flush=True)

    # 2) Model, optimizer, scheduler
    model = cfg.get("_model") or SpanQAModel.from_encoder_name(
        cfg["model"]["name"], dropout=cfg["model"].get("dropout", 0.1)
    )
    if tcfg.get("gradient_checkpointing"):
        model.encoder.gradient_checkpointing_enable()
    model.to(device)
    loader = make_train_loader(train_feats, int(tcfg["batch_size"]), seed)
    grad_accum = int(tcfg.get("grad_accum", 1))
    num_epochs = int(tcfg["num_epochs"])
    total_steps = math.ceil(len(loader) / grad_accum) * num_epochs
    optimizer = build_optimizer(model, float(tcfg["learning_rate"]),
                                float(tcfg.get("weight_decay", 0.01)))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(float(tcfg.get("warmup_ratio", 0.1)) * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_fp16)

    tracker = _init_wandb(cfg)
    log_fn = tracker.log if tracker is not None else None

    # 3) Vòng epoch: train → đánh giá val (tune τ nếu `auto`) → giữ checkpoint F1 tốt nhất
    best: dict[str, Any] = {"f1": -1.0}
    history = []
    for epoch in range(1, num_epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, scheduler, scaler, device, use_fp16,
                               grad_accum, float(tcfg.get("max_grad_norm", 1.0)),
                               int(tcfg.get("log_every", 50)), log_fn)
        nbest = predict_nbest(model, val_recs, val_feats, cfg, device, use_fp16)
        tau, preds, null_odds, metrics = score_with_threshold(nbest, val_recs,
                                                               post.get("null_threshold", 0.0))
        history.append({"epoch": epoch, "train_loss": round(loss, 4), **metrics})
        print(f"epoch {epoch}: loss={loss:.4f} EM={metrics['exact']} F1={metrics['f1']} @τ={tau} "
              f"(HasAns F1={metrics['HasAns_f1']}, NoAns={metrics['NoAns_exact']})", flush=True)
        if log_fn is not None:
            log_fn({f"val/{k}": v for k, v in metrics.items()} | {"epoch": epoch})
        if metrics["f1"] > best["f1"]:
            best = {"f1": metrics["f1"], "epoch": epoch, "metrics": metrics, "tau": tau,
                    "preds": preds, "null_odds": null_odds, "nbest": nbest}
            if cfg.get("save_checkpoint", True):
                ckpt = out_dir / "checkpoint-best"
                model.save_pretrained(ckpt)
                tokenizer.save_pretrained(ckpt)
                # τ đi kèm checkpoint để predictor (T2-TV1-04) nạp lại đúng ngưỡng.
                _write_json(ckpt / THRESHOLD_FILE, {"null_threshold": tau, "tuned_on": "val",
                                                    "exp_id": cfg["exp_id"], "epoch": epoch})

    # 4) Ghi dự đoán (outputs/, không commit) và file kết quả nhỏ (results/, có commit)
    _write_split_outputs(out_dir, "val", best["preds"], best["null_odds"], best["nbest"])
    _write_json(out_dir / "config.json", _public_cfg(cfg))
    result = {
        "exp_id": cfg["exp_id"],
        "module": "qa",
        "description": cfg.get("description", ""),
        "owner": "tv1",
        "date": date.today().isoformat(),
        "config_path": cfg.get("_config_path", ""),
        "config": _public_cfg(cfg),
        "git_commit": _git_commit(),
        "wandb_url": tracker.url if tracker is not None else "",
        "split": "val",
        "n_examples": len(val_recs),
        "n_train_examples": len(train_recs),
        "hardware": _hardware(),
        "runtime_minutes": round((time.time() - t0) / 60, 1),
        "null_threshold_used": best["tau"],
        "best_epoch": best["epoch"],
        "metrics": best["metrics"],
        "history": history,
        "artifacts": {"predictions": str(Path(cfg["output_dir"]) / "predictions_val.json")},
    }
    results_dir = _resolve(cfg.get("results_dir", "results/qa"))
    _write_json(results_dir / f"{cfg['exp_id']}.json", result)
    if tracker is not None:
        tracker.finish()
    return result


def run_eval(cfg: dict[str, Any], split: str = "test",
             checkpoint: str | None = None) -> dict[str, Any]:
    """Đánh giá checkpoint đã huấn luyện trên `split` với τ tune trên val; ghi file kết quả.

    Các bước:
    1. Nạp checkpoint: thư mục local (mặc định `<output_dir>/checkpoint-best`) hoặc HF Hub id.
    2. Dự đoán val → tune τ (nếu `postprocess.null_threshold` là `auto`, ngược lại dùng số cố
       định). Tính lại τ trên val thay vì đọc `null_threshold.json`, để τ luôn khớp đúng
       checkpoint đang đánh giá.
    3. Dự đoán `split` → áp NGUYÊN τ đó → EM/F1. Không truyền null_odds vào `evaluate` cho
       test để không sinh ra "τ tốt nhất trên test" (không được tune trên test).
    4. Ghi `predictions/null_odds/nbest_{split}` vào output_dir và cập nhật
       `results/qa/<exp_id>.json` (giữ thông tin huấn luyện nếu file đã có).
    """
    t0 = time.time()
    set_seed(int(cfg.get("seed", 42)))
    if split == "val":
        raise ValueError("run_eval dùng cho test; số val đã có từ lúc huấn luyện")
    dcfg = cfg["data"]
    post = cfg.get("postprocess", {})
    device = _device()
    use_fp16 = bool(cfg["train"].get("fp16", True)) and device.type == "cuda"
    out_dir = _resolve(cfg["output_dir"])
    ckpt = _resolve_checkpoint(checkpoint or str(Path(cfg["output_dir"]) / "checkpoint-best"))
    print(f"Nạp checkpoint: {ckpt} | device={device}", flush=True)
    model = SpanQAModel.from_pretrained(ckpt).to(device)
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    _, prep_eval = make_featurizers(cfg, tokenizer)

    # Bước 2: τ từ val
    val_recs = read_jsonl(_resolve(dcfg["val"]))
    val_feats = prep_eval(val_recs)
    val_nbest = predict_nbest(model, val_recs, val_feats, cfg, device, use_fp16)
    tau, val_preds, val_odds, val_metrics = score_with_threshold(
        val_nbest, val_recs, post.get("null_threshold", "auto"))
    print(f"val: τ={tau} EM={val_metrics['exact']} F1={val_metrics['f1']}", flush=True)

    # Bước 3: áp τ cho split cần đánh giá
    recs = read_jsonl(_resolve(dcfg[split]))
    feats = prep_eval(recs)
    nbest = predict_nbest(model, recs, feats, cfg, device, use_fp16)
    preds, null_odds = apply_null_threshold(nbest, tau)
    metrics = evaluate(preds, recs)
    print(f"{split}: EM={metrics['exact']} F1={metrics['f1']} (HasAns F1={metrics['HasAns_f1']}, "
          f"NoAns={metrics['NoAns_exact']})", flush=True)

    # Bước 4: ghi file
    _write_split_outputs(out_dir, "val", val_preds, val_odds, val_nbest)
    _write_split_outputs(out_dir, split, preds, null_odds, nbest)
    results_path = _resolve(cfg.get("results_dir", "results/qa")) / f"{cfg['exp_id']}.json"
    result = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {
        "exp_id": cfg["exp_id"], "module": "qa", "description": cfg.get("description", ""),
        "owner": "tv1", "config_path": cfg.get("_config_path", ""), "config": _public_cfg(cfg),
    }
    if "metrics" in result and result.get("split") == "val":
        # Số val và τ lúc huấn luyện (có thể là τ cố định cũ) được đổi tên để không lẫn với τ
        # và metric của lần đánh giá này.
        result["train_val_metrics"] = result.pop("metrics")
        if "null_threshold_used" in result:
            result["train_null_threshold"] = result.pop("null_threshold_used")
    result.update({
        "eval_config": _public_cfg(cfg),  # config lúc đánh giá; `config` là config lúc train
        "date": date.today().isoformat(),
        "eval_git_commit": _git_commit(),
        "split": split,
        "n_examples": len(recs),
        "eval_hardware": _hardware(),
        "eval_runtime_minutes": round((time.time() - t0) / 60, 1),
        "null_threshold": tau,
        "null_threshold_tuned_on": "val" if post.get("null_threshold", "auto") in (None, "auto")
        else "fixed",
        "metrics": metrics,
        "val_metrics": val_metrics,
        # CI 95% của EM/F1 trên `split` (1000 lần bootstrap, seed của config).
        "ci95": bootstrap_ci95(preds, recs, seed=int(cfg.get("seed", 42))),
    })
    result.setdefault("artifacts", {})
    result["artifacts"].update({
        "checkpoint": checkpoint or str(Path(cfg["output_dir"]) / "checkpoint-best"),
        "predictions": str(Path(cfg["output_dir"]) / f"predictions_{split}.json"),
    })
    _write_json(results_path, result)
    return result


# ---------------------------------------------------------------- tiền xử lý theo loại model
FeatureFn = Callable[[list[dict]], dict[str, list]]


def make_featurizers(cfg: dict[str, Any], tokenizer: Any) -> tuple[FeatureFn, FeatureFn]:
    """Trả `(prep_train, prep_eval)` theo `model.type`: `xlmr` (fast tokenizer, offset có sẵn)
    hoặc `phobert` (tách từ + căn chỉnh, `phobert_align`).

    Với PhoBERT, `preprocess.segmenter` chọn bộ tách từ: `vncorenlp` (RDRSegmenter, mặc định,
    khớp lúc pretrain) hoặc `syllable` (không ghép từ, ablation E1.6). Test có thể truyền sẵn
    hàm tách từ qua khóa nội bộ `cfg["_segment_fn"]` để không cần Java.
    """
    kw = _pp_kwargs(cfg["preprocess"])
    if cfg["model"].get("type", "xlmr") != "phobert":
        return (lambda recs: preprocess.prepare_train_features(recs, tokenizer, **kw),
                lambda recs: preprocess.prepare_eval_features(recs, tokenizer, **kw))
    seg = cfg.get("_segment_fn") or _load_segmenter(cfg["preprocess"])
    return (lambda recs: phobert_align.prepare_train_features(recs, tokenizer, seg, **kw),
            lambda recs: phobert_align.prepare_eval_features(recs, tokenizer, seg, **kw))


def _load_segmenter(pcfg: dict[str, Any]) -> phobert_align.SegmentFn:
    name = pcfg.get("segmenter", "vncorenlp")
    if name == "syllable":
        return phobert_align.syllable_segmenter
    if name == "vncorenlp":
        return phobert_align.load_rdrsegmenter(
            _resolve(pcfg.get("vncorenlp_dir", "outputs/cache/vncorenlp")))
    raise ValueError(f"preprocess.segmenter không hỗ trợ: {name!r} (vncorenlp | syllable)")


# ---------------------------------------------------------------- phụ trợ
def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _pp_kwargs(pcfg: dict[str, Any]) -> dict[str, int]:
    """Tham số tiền xử lý lấy từ mục `preprocess` của config."""
    return {
        "max_length": int(pcfg["max_length"]),
        "doc_stride": int(pcfg["doc_stride"]),
        "max_question_tokens": int(pcfg.get("max_question_tokens", 64)),
    }


def _resolve_checkpoint(path_or_hub_id: str) -> Path:
    """Thư mục local nếu tồn tại; ngược lại coi là HF Hub id và tải về cache (cần HF_TOKEN nếu
    repo private)."""
    local = _resolve(path_or_hub_id)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=path_or_hub_id, repo_type="model"))


def _write_split_outputs(
    out_dir: Path, split: str, preds: dict[str, str], null_odds: dict[str, float],
    nbest: dict[str, dict[str, Any]],
) -> None:
    """Ghi predictions/null_odds (JSON) và n-best (JSONL) của một split (docs/03 §3.6)."""
    _write_json(out_dir / f"predictions_{split}.json", preds)
    _write_json(out_dir / f"null_odds_{split}.json", null_odds)
    with (out_dir / f"nbest_{split}.jsonl").open("w", encoding="utf-8") as f:
        for row in nbest_records(nbest):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _init_wandb(cfg: dict[str, Any]) -> Any:
    """Bật W&B nếu config cho phép và có gói `wandb`; không có thì chạy tiếp, chỉ in log.

    TODO(TV1): đổi sang `viqa.common.tracking.init_tracking` khi có; module này thuộc TV2 và
    chưa tồn tại (kiểm tra 04/12/2026: `viqa.common` chỉ có config, io, paths, seed).
    """
    wcfg = cfg.get("wandb", {})
    if not wcfg.get("enabled", False):
        return None
    try:
        import wandb
    except ImportError:
        print("Chưa cài wandb → bỏ qua log W&B.")
        return None
    return wandb.init(project=wcfg.get("project", "viqa-rag"), entity=wcfg.get("entity"),
                      name=cfg["exp_id"], job_type="train", config=_public_cfg(cfg))


def _public_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Config bỏ các khóa nội bộ (bắt đầu bằng `_`) để ghi ra file."""
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def _hardware() -> str:
    if torch.cuda.is_available():
        return f"{torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}"
    return "CPU"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
