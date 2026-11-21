"""Lớp bọc LLM (LLMGenerator) phục vụ sinh câu trả lời theo lô (batch).

Hỗ trợ nạp mô hình fp16, lượng tử hóa 4-bit NF4 (bitsandbytes), nạp LoRA adapter,
padding trái và giải mã tham lam (greedy decoding) theo đúng đặc tả:
docs/modules/05-sinh-cau-tra-loi-va-rag.md.
"""

import gc
import time
from typing import Any


class LLMGenerator:
    """Bộ sinh câu trả lời dùng LLM mã nguồn mở (Qwen, Vistral, SeaLLMs...)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        quantization: str = "4bit",
        adapter: str | None = None,
        gen_cfg: dict[str, Any] | None = None,
        lazy: bool = False,
    ) -> None:
        """Khởi tạo generator.

        Args:
            model_id: Tên mô hình trên Hugging Face Hub hoặc đường dẫn cục bộ.
            quantization: 'none' (fp16), '4bit' (NF4) hoặc '8bit'.
            adapter: Đường dẫn checkpoint hoặc HF id của LoRA adapter (tùy chọn).
            gen_cfg: Các tham số sinh câu trả lời (max_new_tokens, do_sample...).
            lazy: Nếu True, hoãn việc nạp trọng số mô hình cho đến khi gọi generate().
        """
        self.model_id = model_id
        self.quantization = quantization
        self.adapter = adapter

        # Cấu hình sinh mặc định: greedy decoding, tối đa 128 token mới
        self.gen_cfg: dict[str, Any] = {
            "max_new_tokens": 128,
            "do_sample": False,
        }
        if gen_cfg:
            self.gen_cfg.update(gen_cfg)

        self.model = None
        self.tokenizer = None
        self._is_loaded = False

        if not lazy:
            self.load()

    def load(self) -> None:
        """Tải tokenizer và nạp mô hình vào bộ nhớ GPU/CPU."""
        if self._is_loaded:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print(f"[LLMGenerator] Đang nạp tokenizer cho '{self.model_id}'...")
        # Đặt padding_side='left' là bắt buộc cho decoder-only khi sinh theo batch
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            padding_side="left",
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
        }

        # Kiểm tra thiết bị
        if torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"
            if self.quantization == "4bit":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            elif self.quantization == "8bit":
                load_kwargs["load_in_8bit"] = True
            elif self.quantization == "none":
                load_kwargs["torch_dtype"] = torch.float16
        else:
            # Chế độ CPU dự phòng: không dùng bitsandbytes
            load_kwargs["torch_dtype"] = torch.float32

        print(f"[LLMGenerator] Đang tải mô hình '{self.model_id}' (quant={self.quantization})...")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)

        # Nạp LoRA adapter nếu có yêu cầu (thí nghiệm E5.1)
        if self.adapter:
            try:
                from peft import PeftModel

                print(f"[LLMGenerator] Đang gắn LoRA adapter: '{self.adapter}'...")
                self.model = PeftModel.from_pretrained(self.model, self.adapter)
            except ImportError:
                print(
                    "[CẢNH BÁO] Chưa cài đặt thư viện 'peft'. Không thể nạp adapter. "
                    "Bỏ qua adapter và dùng mô hình nền."
                )

        self._is_loaded = True
        print(f"[LLMGenerator] Nạp mô hình hoàn tất trên thiết bị: {self.model.device}")

    def warmup(self) -> None:
        """Chạy một prompt ngắn để khởi động CUDA kernels và đo độ trễ chuẩn xác."""
        if not self._is_loaded:
            self.load()

        dummy_messages = [[{"role": "user", "content": "Xin chào"}]]
        self.generate(dummy_messages)

    def generate(
        self,
        batch_messages: list[list[dict[str, str]]],
    ) -> list[dict[str, Any]]:
        """Sinh câu trả lời cho một lô (batch) các danh sách messages.

        Args:
            batch_messages: Danh sách các cuộc trò chuyện, mỗi cuộc trò chuyện là một list message.
                Ví dụ: `[[{"role": "system", ...}, {"role": "user", ...}], ...]`

        Returns:
            Danh sách kết quả cho từng phần tử trong batch:
            `[{"text": str, "n_in": int, "n_out": int, "ms": float}, ...]`
        """
        if not self._is_loaded:
            self.load()

        import torch

        if not batch_messages:
            return []

        # 1. Định dạng text bằng chat template chuẩn của mô hình
        prompt_texts = [
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            for messages in batch_messages
        ]

        # 2. Tokenize theo lô với padding trái
        inputs = self.tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.model.device)

        input_lengths = [
            torch.sum(mask).item() for mask in inputs["attention_mask"]
        ]

        # 3. Sinh câu trả lời với đo thời gian
        start_time = time.time()
        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    **self.gen_cfg,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
        except torch.cuda.OutOfMemoryError:
            print("[CẢNH BÁO] OOM trong generate batch! Giải phóng VRAM và chuyển sang từng câu...")
            torch.cuda.empty_cache()
            gc.collect()
            # Xử lý tuần tự từng mẫu nếu bị OOM
            return [self.generate([msg])[0] for msg in batch_messages]

        elapsed_ms = (time.time() - start_time) * 1000.0
        avg_ms_per_item = elapsed_ms / len(batch_messages)

        # 4. Giải mã chỉ phần token mới được sinh ra (bỏ qua input prompt)
        results: list[dict[str, Any]] = []
        full_input_len = inputs["input_ids"].shape[1]

        for i in range(len(batch_messages)):
            new_tokens = outputs[i][full_input_len:]
            gen_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            results.append({
                "text": gen_text,
                "n_in": int(input_lengths[i]),
                "n_out": len(new_tokens),
                "ms": round(avg_ms_per_item, 2),
            })

        return results
