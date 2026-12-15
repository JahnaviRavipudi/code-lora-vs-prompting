"""Sample completions from a Hugging Face causal LM, optionally with a LoRA adapter."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GenerationConfig:
    n_samples: int = 1
    temperature: float = 0.0  # 0 means greedy decoding
    top_p: float = 0.95
    max_new_tokens: int = 384
    batch_size: int = 8


def load_model(model_name: str, adapter: str | None = None, load_in_4bit: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # decoder-only models generate from the right

    kwargs = {"device_map": "auto"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompts: list[str], cfg: GenerationConfig) -> list[list[str]]:
    """Return cfg.n_samples raw continuations for each prompt."""
    import torch

    outputs: list[list[str]] = [[] for _ in prompts]
    jobs = [(i, p) for i, p in enumerate(prompts) for _ in range(cfg.n_samples)]
    do_sample = cfg.temperature > 0
    for start in range(0, len(jobs), cfg.batch_size):
        batch = jobs[start : start + cfg.batch_size]
        enc = tokenizer([p for _, p in batch], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=do_sample,
                temperature=cfg.temperature if do_sample else None,
                top_p=cfg.top_p if do_sample else None,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        for (i, _), text in zip(batch, tokenizer.batch_decode(new_tokens, skip_special_tokens=True)):
            outputs[i].append(text)
    return outputs
