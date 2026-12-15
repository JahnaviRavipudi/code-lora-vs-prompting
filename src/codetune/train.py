"""LoRA fine-tuning of a code model on MBPP-derived pairs.

Example (fits a free Colab T4):
    python -m codetune.train --model Qwen/Qwen2.5-Coder-1.5B --out outputs/lora
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .data import load_mbpp_pairs, tokenize_pair

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def pad_batch(features: list[dict], pad_id: int) -> dict:
    """Right-pad a batch; padded labels are -100 so they add nothing to the loss."""
    import torch

    width = max(len(f["input_ids"]) for f in features)

    def pad(seq, value):
        return seq + [value] * (width - len(seq))

    return {
        "input_ids": torch.tensor([pad(f["input_ids"], pad_id) for f in features]),
        "attention_mask": torch.tensor([pad(f["attention_mask"], 0) for f in features]),
        "labels": torch.tensor([pad(f["labels"], -100) for f in features]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    parser.add_argument("--out", default="outputs/lora")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA: 4-bit base weights.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    pairs = load_mbpp_pairs(verify=True)
    random.Random(args.seed).shuffle(pairs)
    n_eval = max(1, int(len(pairs) * args.eval_fraction))
    eval_pairs, train_pairs = pairs[:n_eval], pairs[n_eval:]
    print(f"{len(train_pairs)} training pairs, {len(eval_pairs)} held out")

    def to_ds(ps):
        return Dataset.from_list([tokenize_pair(tokenizer, p, args.max_length) for p in ps])

    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map="auto",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            ),
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, device_map="auto")
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            logging_steps=5,
            eval_strategy="epoch",
            save_strategy="no",
            fp16=torch.cuda.is_available(),
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=to_ds(train_pairs),
        eval_dataset=to_ds(eval_pairs),
        data_collator=lambda feats: pad_batch(feats, tokenizer.pad_token_id),
    )
    trainer.train()

    out = Path(args.out)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    config = {k: v for k, v in vars(args).items()}
    config["train_pairs"], config["eval_pairs"] = len(train_pairs), len(eval_pairs)
    config["log_history"] = trainer.state.log_history
    (out / "training_run.json").write_text(json.dumps(config, indent=2))
    print(f"Saved LoRA adapter to {out}")


if __name__ == "__main__":
    main()
