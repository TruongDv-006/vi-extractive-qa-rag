"""Fine-tune QLoRA cho LLM nhỏ (Qwen2.5-1.5B-Instruct) trên dữ liệu SFT có trích dẫn `[i]`.

Task: T3-TV1-01 (TV1), thí nghiệm E5.1. Đặc tả: docs/modules/06-lora.md §5, §7.

Hai phần:

1. **Phần thuần (chạy CPU, có test):** biến mỗi mẫu SFT (schema docs/03 §3.8) thành
   `input_ids` + `labels`, trong đó **chỉ token của câu trả lời assistant được tính loss**
   (token prompt gán nhãn -100); bỏ hẳn mẫu dài quá `max_seq_len` thay vì cắt; gom batch với
   padding bên phải.
2. **Phần GPU (`run`):** nạp mô hình nền 4-bit NF4 (bitsandbytes), gắn LoRA (peft) rồi huấn
   luyện bằng `transformers.Trainer`. Các thư viện GPU chỉ được import bên trong hàm để test
   CPU không cần cài peft/bitsandbytes.

Vì sao chỉ tính loss trên câu trả lời: prompt gồm system + 3–5 đoạn văn (~1.200 token) còn câu
trả lời chỉ vài token. Nếu tính loss trên cả chuỗi, gần như toàn bộ gradient đến từ việc "học
thuộc" đoạn văn ViQuAD, không phải từ việc chọn đáp án, trích đúng `[i]` hay từ chối.

Vì sao dùng `Trainer` thay cho `trl.SFTTrainer`: tự tạo `labels` (đã mask) thì `Trainer` là đủ,
và tránh API của trl thay đổi liên tục giữa các phiên bản (chat template của Qwen2.5 cũng không
có thẻ `{% generation %}` mà `assistant_only_loss` của trl cần).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from viqa.common.paths import resolve

IGNORE_INDEX = -100  # nhãn bị CrossEntropyLoss bỏ qua (mặc định của PyTorch/transformers)


class ChatTokenizer(Protocol):
    """Phần giao diện tokenizer mà phần thuần cần (tokenizer HF thật thỏa mãn giao diện này)."""

    pad_token_id: int | None

    def apply_chat_template(
        self, conversation: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool
    ) -> Any: ...


# ---------------------------------------------------------------- phần thuần (CPU)
def chat_template_ids(
    tokenizer: ChatTokenizer, messages: list[dict[str, str]], add_generation_prompt: bool
) -> list[int]:
    """Gọi `apply_chat_template(tokenize=True)` và luôn trả về `list[int]`.

    Kiểu trả về khác nhau giữa các phiên bản transformers: v4 trả list id, còn v5 trả
    `BatchEncoding` (một dict có `input_ids`, `attention_mask`). Nếu gọi `list()` thẳng lên dict
    thì chỉ được danh sách **tên khóa**, prompt và chuỗi đầy đủ trông "bằng nhau" và mọi mẫu bị
    báo câu trả lời rỗng (lỗi gặp trên Kaggle ngày 01/12/2026). Hàm này lấy `input_ids` nếu
    là dict, đổi tensor/mảng về list, bỏ chiều batch 1, rồi kiểm tra mọi phần tử là số nguyên.
    """
    out: Any = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt
    )
    if isinstance(out, Mapping):
        out = out["input_ids"]
    if hasattr(out, "tolist"):  # torch.Tensor hoặc numpy.ndarray
        out = out.tolist()
    ids = list(out)
    if len(ids) == 1 and isinstance(ids[0], list | tuple):  # dạng batch [[...]]
        ids = list(ids[0])
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise TypeError(f"apply_chat_template không trả về danh sách id số nguyên: {ids[:5]!r}")
    return ids
def tokenize_sft_example(
    example: Mapping[str, Any], tokenizer: ChatTokenizer, max_seq_len: int
) -> dict[str, list[int]] | None:
    """Mã hóa một mẫu SFT; trả `None` nếu dài hơn `max_seq_len` (để bỏ, không cắt).

    Cách mask: mã hóa hai lần bằng **cùng** chat template của mô hình:
    - `prompt_ids` = messages trừ lượt assistant cuối, `add_generation_prompt=True`
      (kết thúc bằng `<|im_start|>assistant\\n`, đúng như lúc suy luận);
    - `full_ids` = toàn bộ messages (thêm câu trả lời và `<|im_end|>`, chính là eos của Qwen,
      nên mô hình học được lúc nào dừng).
    `prompt_ids` phải là tiền tố của `full_ids`; phần còn lại là câu trả lời, chỉ phần đó có
    nhãn. Nếu template không thỏa tính chất tiền tố thì báo lỗi thay vì mask sai lặng lẽ.

    Không cắt mẫu dài: cắt bên phải làm mất đúng phần câu trả lời (mẫu thành toàn -100), cắt
    bên trái làm mất system prompt/đoạn văn đầu (lệch với lúc suy luận).
    """
    messages = [dict(m) for m in example["messages"]]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError(f"{example.get('id')}: mẫu SFT phải kết thúc bằng lượt assistant")
    prompt_ids = chat_template_ids(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = chat_template_ids(tokenizer, messages, add_generation_prompt=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"{example.get('id')}: prompt không phải tiền tố của chuỗi đầy đủ")
    if len(full_ids) <= len(prompt_ids):
        raise ValueError(f"{example.get('id')}: câu trả lời rỗng sau khi mã hóa")
    if len(full_ids) > max_seq_len:
        return None
    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "labels": labels}


def tokenize_sft_split(
    examples: Iterable[Mapping[str, Any]], tokenizer: ChatTokenizer, max_seq_len: int
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """Mã hóa cả split, bỏ mẫu quá dài và trả thống kê (để ghi vào file kết quả).

    Thống kê tách riêng số mẫu bị bỏ theo `is_impossible`: nếu mẫu dài bị bỏ lệch về một loại
    thì tỉ lệ câu không có đáp án lúc huấn luyện sẽ khác dữ liệu gốc.
    """
    kept: list[dict[str, list[int]]] = []
    lengths: list[int] = []
    n_total = 0
    dropped = {"has_ans": 0, "no_ans": 0}
    n_answer_tokens = 0
    for example in examples:
        n_total += 1
        item = tokenize_sft_example(example, tokenizer, max_seq_len)
        if item is None:
            dropped["no_ans" if example.get("is_impossible") else "has_ans"] += 1
            continue
        kept.append(item)
        lengths.append(len(item["input_ids"]))
        n_answer_tokens += sum(label != IGNORE_INDEX for label in item["labels"])
    lengths.sort()
    stats = {
        "n_total": n_total,
        "n_kept": len(kept),
        "n_dropped_too_long": dropped["has_ans"] + dropped["no_ans"],
        "dropped_by_type": dropped,
        "max_seq_len": max_seq_len,
        "tokens_p50": lengths[len(lengths) // 2] if lengths else 0,
        "tokens_max": lengths[-1] if lengths else 0,
        "answer_tokens_mean": round(n_answer_tokens / len(kept), 2) if kept else 0.0,
    }
    return kept, stats


def pad_batch(
    features: Sequence[Mapping[str, Sequence[int]]], pad_token_id: int
) -> dict[str, list[list[int]]]:
    """Padding **bên phải** đến độ dài dài nhất trong batch (dạng list, chưa thành tensor).

    Huấn luyện dùng padding phải (vị trí token thật bắt đầu từ 0, khớp với lúc tiền huấn luyện);
    sinh văn bản thì ngược lại, dùng padding trái. Vị trí pad: `attention_mask = 0` và
    `labels = -100` nên không ảnh hưởng attention lẫn loss.
    """
    width = max(len(f["input_ids"]) for f in features)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        n_pad = width - len(f["input_ids"])
        batch["input_ids"].append(list(f["input_ids"]) + [pad_token_id] * n_pad)
        batch["attention_mask"].append([1] * len(f["input_ids"]) + [0] * n_pad)
        batch["labels"].append(list(f["labels"]) + [IGNORE_INDEX] * n_pad)
    return batch


class PadCollator:
    """Collator cho `Trainer`: gọi `pad_batch` rồi đổi sang tensor `torch.long`."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, Any]:
        import torch

        batch = pad_batch(features, self.pad_token_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


def compat_training_kwargs(
    supported: set[str], *, warmup_ratio: float, group_by_length: bool
) -> dict[str, Any]:
    """Đổi hai tham số bị đổi tên ở transformers v5 sang đúng tên của bản đang cài.

    `supported` là tên các trường của `TrainingArguments` (lấy bằng `dataclasses.fields`).
    - Warmup: v4 có `warmup_ratio`; v5 bỏ nó, `warmup_steps` nhận số thực trong [0, 1) và
      hiểu là tỉ lệ trên tổng số bước. Với v5 ta truyền float để không bị hiểu thành số bước.
    - Gom chuỗi cùng độ dài: v4 có `group_by_length=True`; v5 dùng
      `train_sampling_strategy="group_by_length"` (mặc định "random").
    Lỗi gặp trên Kaggle ngày 01/12/2026: `unexpected keyword argument 'warmup_ratio'`.
    """
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError(f"warmup_ratio phải nằm trong [0, 1), nhận {warmup_ratio}")
    kwargs: dict[str, Any] = {}
    if "warmup_ratio" in supported:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in supported:
        kwargs["warmup_steps"] = float(warmup_ratio)
    else:
        raise TypeError("TrainingArguments không có warmup_ratio lẫn warmup_steps")
    if "group_by_length" in supported:
        kwargs["group_by_length"] = group_by_length
    elif "train_sampling_strategy" in supported:
        kwargs["train_sampling_strategy"] = "group_by_length" if group_by_length else "random"
    elif group_by_length:
        raise TypeError("TrainingArguments không hỗ trợ gom chuỗi theo độ dài")
    return kwargs


# ---------------------------------------------------------------- phần GPU
def load_qlora_model(cfg: Mapping[str, Any]) -> tuple[Any, Any]:
    """Nạp tokenizer và mô hình nền 4-bit NF4, rồi gắn LoRA. Trả về (model, tokenizer).

    - NF4 + double quantization: trọng số nền lưu 4-bit (khoảng 1 GB cho 1.5B), hằng số lượng tử
      cũng được lượng tử hóa lần nữa để tiết kiệm thêm bộ nhớ.
    - compute dtype fp16 vì T4 không hỗ trợ bf16; attention dùng `sdpa` (T4 không có
      FlashAttention-2).
    - `prepare_model_for_kbit_training`: đưa các tham số không lượng tử (LayerNorm, embedding
      đầu ra) về fp32 để ổn định số học và bật gradient checkpointing.
    - Chỉ ma trận LoRA A, B được cập nhật; B khởi tạo bằng 0 nên lúc đầu mô hình y hệt mô hình nền.
    """
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    qcfg, lcfg, tcfg = cfg["quantization"], cfg["lora"], cfg["train"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer không có pad_token; cần đặt trước khi huấn luyện")
    tokenizer.padding_side = "right"

    compute_dtype = getattr(torch, qcfg["compute_dtype"])
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=qcfg["load_in_4bit"],
        bnb_4bit_quant_type=qcfg["quant_type"],
        bnb_4bit_use_double_quant=qcfg["double_quant"],
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        device_map={"": 0},
    )
    model.config.use_cache = False  # cache KV vô ích khi huấn luyện và xung đột với checkpointing
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=tcfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["alpha"],
        lora_dropout=lcfg["dropout"],
        target_modules=list(lcfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    return model, tokenizer


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Huấn luyện E5.1 đầy đủ: nạp dữ liệu SFT → mã hóa → QLoRA → lưu adapter và file kết quả.

    Đầu ra:
    - `output_dir/checkpoint-*` (lưu mỗi `save_steps` để tiếp tục khi Kaggle ngắt phiên) và
      `output_dir/adapter/` (adapter tốt nhất theo loss val, vài chục MB);
    - `results/lora/<exp_id>_train.json`: siêu tham số, thống kê dữ liệu, loss, thời gian, git
      commit, link W&B. (`results/lora/E5.1.json` dành cho so sánh base với LoRA, T3-TV1-02.)
    """
    from transformers import Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    from viqa.common.io import read_jsonl, write_json

    set_seed(cfg["seed"])
    tcfg, dcfg, wcfg = cfg["train"], cfg["data"], cfg.get("wandb", {})
    output_dir = resolve(cfg["output_dir"])
    use_wandb = bool(wcfg.get("enabled", False))
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", wcfg.get("project", "viqa-rag"))

    model, tokenizer = load_qlora_model(cfg)
    max_seq_len = int(tcfg["max_seq_len"])
    train_set, train_stats = tokenize_sft_split(
        read_jsonl(resolve(dcfg["train_file"])), tokenizer, max_seq_len
    )
    val_set, val_stats = tokenize_sft_split(
        read_jsonl(resolve(dcfg["val_file"])), tokenizer, max_seq_len
    )
    print(f"[train] {json.dumps(train_stats, ensure_ascii=False)}")
    print(f"[val]   {json.dumps(val_stats, ensure_ascii=False)}")
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Tham số huấn luyện: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    import dataclasses

    supported = {f.name for f in dataclasses.fields(TrainingArguments)}
    version_kwargs = compat_training_kwargs(
        supported,
        warmup_ratio=tcfg["warmup_ratio"],
        group_by_length=tcfg.get("group_by_length", True),
    )
    common_kwargs = dict(
        output_dir=str(output_dir),
        run_name=cfg["exp_id"],
        seed=cfg["seed"],
        num_train_epochs=tcfg["num_epochs"],
        max_steps=tcfg.get("max_steps", -1),  # > 0 thì ghi đè num_epochs (dùng cho smoke test)
        learning_rate=tcfg["learning_rate"],
        lr_scheduler_type=tcfg["scheduler"],
        weight_decay=tcfg.get("weight_decay", 0.0),
        max_grad_norm=tcfg.get("max_grad_norm", 1.0),
        per_device_train_batch_size=tcfg["batch_size"],
        per_device_eval_batch_size=tcfg.get("eval_batch_size", tcfg["batch_size"]),
        gradient_accumulation_steps=tcfg["grad_accum"],
        gradient_checkpointing=tcfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=tcfg["optim"],
        fp16=True,
        logging_steps=tcfg.get("logging_steps", 10),
        eval_strategy="steps",
        eval_steps=tcfg["eval_steps"],
        save_strategy="steps",
        save_steps=tcfg["eval_steps"],  # phải trùng eval_steps để chọn được checkpoint tốt nhất
        save_total_limit=tcfg.get("save_total_limit", 2),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,  # dữ liệu đã là input_ids/labels, không qua tokenizer nữa
        dataloader_num_workers=cfg.get("num_workers", 0),
        report_to=["wandb"] if use_wandb else [],
    )
    all_kwargs = {**common_kwargs, **version_kwargs}
    unknown = sorted(set(all_kwargs) - supported)
    if unknown:  # báo hết một lần, không để Kaggle lỗi lần lượt từng tham số
        raise TypeError(f"TrainingArguments của bản transformers này không có: {unknown}")
    args = TrainingArguments(**all_kwargs)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    last_ckpt = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
    if last_ckpt:
        print(f"Tiếp tục từ {last_ckpt}")
    start = time.time()
    train_output = trainer.train(resume_from_checkpoint=last_ckpt)
    runtime_min = round((time.time() - start) / 60, 1)
    eval_metrics = trainer.evaluate()

    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))  # chỉ lưu trọng số LoRA, không merge
    tokenizer.save_pretrained(str(adapter_dir))

    hub_repo = (cfg.get("hub") or {}).get("repo_id")
    if hub_repo and os.environ.get("HF_TOKEN"):
        trainer.model.push_to_hub(hub_repo, private=True)
        tokenizer.push_to_hub(hub_repo, private=True)
    elif hub_repo:
        print("Thiếu HF_TOKEN → không đẩy adapter lên HF Hub")

    result = {
        "exp_id": cfg["exp_id"],
        "description": cfg.get("description", ""),
        "base_model": cfg["base_model"],
        "prompt_version": dcfg["prompt_version"],
        "few_shot": dcfg["few_shot"],
        "data": {"train": train_stats, "val": val_stats},
        "trainable_params": trainable,
        "total_params": total,
        "train_loss": round(train_output.training_loss, 4),
        "best_eval_loss": round(eval_metrics["eval_loss"], 4),
        "best_checkpoint": _relative(trainer.state.best_model_checkpoint),
        "global_steps": trainer.state.global_step,
        "log_history": trainer.state.log_history,
        "runtime_minutes": runtime_min,
        "adapter_dir": _relative(adapter_dir),
        "hub_repo": hub_repo or "",
        "hardware": _hardware(),
        "library_versions": _library_versions(),
        "git_commit": _git_commit(),
        "wandb_url": _wandb_url() if use_wandb else "",
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }
    write_json(result, resolve(cfg["results_dir"]) / f"{cfg['exp_id']}_train.json")
    return result


# ---------------------------------------------------------------- tiện ích
def _relative(path: str | Path | None) -> str:
    """Đường dẫn tương đối với gốc repo (nếu được) để file kết quả không chứa đường dẫn máy."""
    if not path:
        return ""
    try:
        return Path(path).resolve().relative_to(resolve(".")).as_posix()
    except ValueError:
        return str(path)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=resolve("."),
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except OSError:
        return ""


def _hardware() -> str:
    import torch

    if torch.cuda.is_available():
        return f"{torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}"
    return "CPU"


def _library_versions() -> dict[str, str]:
    """Phiên bản thư viện thực tế của lần chạy (API của peft/bitsandbytes hay đổi)."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = ""
    return versions


def _wandb_url() -> str:
    try:
        import wandb
    except ImportError:
        return ""
    return wandb.run.url if wandb.run is not None else ""
