"""Huấn luyện và đánh giá Extractive QA (XLM-R) bằng vòng lặp PyTorch tự viết.

Task: T1-TV1-07 (bản tối thiểu cho smoke E1.0; T2-TV1-01 mở rộng cho E1.1).
Đặc tả: docs/modules/03-extractive-qa.md §5.4.

Vì sao tự viết vòng lặp thay vì HF `Trainer`?
    Smoke chỉ cần các bước cơ bản, và vòng lặp tự viết dễ giải thích khi vấn đáp: forward →
    loss → backward (có GradScaler cho fp16) → cộng dồn gradient → bước optimizer → scheduler.
    Không phụ thuộc `datasets` và tránh khác biệt API của `Trainer` giữa transformers 4.x/5.x.

Luồng `run(cfg)`:
    đọc split → (lấy `train_fraction` câu hỏi) → tiền xử lý → mỗi epoch: train → dự đoán val
    → hậu xử lý → EM/F1 → giữ checkpoint F1 tốt nhất → ghi dự đoán và file kết quả.

Các helper `_read_jsonl`, `_set_seed` là bản tạm, sẽ đổi sang `viqa.common` (TV2) khi có.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from viqa.evaluation.qa_metrics import evaluate
from viqa.qa.model import SpanQAModel
from viqa.qa.postprocess import postprocess_predictions
from viqa.qa.preprocess import prepare_eval_features, prepare_train_features

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- tiện ích tạm (TODO: common)
def _read_jsonl(path: str | Path) -> list[dict]:
    """Đọc JSONL UTF-8. TODO(TV1): đổi sang `viqa.common.io.read_jsonl` khi TV2 merge."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _set_seed(seed: int) -> None:
    """Cố định seed. TODO(TV1): đổi sang `viqa.common.seed.set_seed` khi TV2 merge."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


# ---------------------------------------------------------------- điều phối
def run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Huấn luyện + đánh giá trên val theo config; ghi outputs/ và results/. Trả dict kết quả."""
    t0 = time.time()
    seed = int(cfg.get("seed", 42))
    _set_seed(seed)
    dcfg, pcfg, tcfg = cfg["data"], cfg["preprocess"], cfg["train"]
    post = cfg.get("postprocess", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(tcfg.get("fp16", True)) and device.type == "cuda"  # fp16 chỉ trên GPU
    out_dir = _resolve(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Dữ liệu
    train_recs = subsample(_read_jsonl(_resolve(dcfg["train"])), dcfg.get("train_fraction", 1.0),
                           seed)
    val_recs = _read_jsonl(_resolve(dcfg["val"]))
    if dcfg.get("val_limit"):  # chỉ dùng khi chạy thử nhanh / test
        val_recs = val_recs[: int(dcfg["val_limit"])]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer", cfg["model"]["name"]))
    pp_kwargs = {
        "max_length": pcfg["max_length"],
        "doc_stride": pcfg["doc_stride"],
        "max_question_tokens": pcfg.get("max_question_tokens", 64),
    }
    train_feats = prepare_train_features(train_recs, tokenizer, **pp_kwargs)
    val_feats = prepare_eval_features(val_recs, tokenizer, **pp_kwargs)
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

    # 3) Vòng epoch: train → đánh giá val → giữ checkpoint F1 tốt nhất
    null_threshold = post.get("null_threshold", 0.0)
    tau = 0.0 if null_threshold in (None, "auto") else float(null_threshold)
    best: dict[str, Any] = {"f1": -1.0}
    history = []
    for epoch in range(1, num_epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, scheduler, scaler, device, use_fp16,
                               grad_accum, float(tcfg.get("max_grad_norm", 1.0)),
                               int(tcfg.get("log_every", 50)), log_fn)
        s_log, e_log = predict_logits(model, val_feats, int(tcfg.get("eval_batch_size", 64)),
                                      device, use_fp16)
        preds, null_odds = postprocess_predictions(
            val_recs, val_feats, s_log, e_log, n_best=int(post.get("n_best", 20)),
            max_answer_tokens=int(post.get("max_answer_tokens", 30)), null_threshold=tau,
        )
        metrics = evaluate(preds, val_recs, null_odds)
        history.append({"epoch": epoch, "train_loss": round(loss, 4), **metrics})
        print(f"epoch {epoch}: loss={loss:.4f} EM={metrics['exact']} F1={metrics['f1']} "
              f"(HasAns F1={metrics['HasAns_f1']}, NoAns={metrics['NoAns_exact']}, "
              f"best_f1={metrics.get('best_f1')} @τ={metrics.get('best_f1_thresh')})", flush=True)
        if log_fn is not None:
            log_fn({f"val/{k}": v for k, v in metrics.items()} | {"epoch": epoch})
        if metrics["f1"] > best["f1"]:
            best = {"f1": metrics["f1"], "epoch": epoch, "metrics": metrics,
                    "preds": preds, "null_odds": null_odds}
            if cfg.get("save_checkpoint", True):
                model.save_pretrained(out_dir / "checkpoint-best")
                tokenizer.save_pretrained(out_dir / "checkpoint-best")

    # 4) Ghi dự đoán (outputs/, không commit) và file kết quả nhỏ (results/, có commit)
    _write_json(out_dir / "predictions_val.json", best["preds"])
    _write_json(out_dir / "null_odds_val.json", best["null_odds"])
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
        "null_threshold_used": tau,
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


# ---------------------------------------------------------------- phụ trợ
def _init_wandb(cfg: dict[str, Any]) -> Any:
    """Bật W&B nếu config cho phép và có gói `wandb`; không có thì chạy tiếp, chỉ in log.

    TODO(TV1): đổi sang `viqa.common.tracking.init_tracking` khi TV2 merge.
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
