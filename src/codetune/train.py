"""LoRA fine-tuning of a code model on MBPP-derived pairs.

Example (fits a free Colab T4):
    python -m codetune.data --out data/mbpp_pairs.jsonl
    python -m codetune.train --model Qwen/Qwen2.5-Coder-1.5B --pairs data/mbpp_pairs.jsonl --out outputs/lora

Without --pairs, the MBPP pairs are built (and verified) on the fly.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .data import Pair, load_mbpp_pairs, read_pairs, tokenize_pair

# Every attention and MLP projection in Qwen2/Llama-style blocks.
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def split_pairs(pairs: list[Pair], eval_fraction: float, seed: int) -> tuple[list[Pair], list[Pair]]:
    """Shuffle with a fixed seed and hold out a fraction (at least one pair) for validation loss."""
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    n_eval = max(1, int(len(pairs) * eval_fraction))
    return pairs[n_eval:], pairs[:n_eval]


def pad_features(features: list[dict], pad_id: int) -> dict:
    """Right-pad a batch to its longest example.

    Padded positions get attention 0 and label -100, so they add nothing to the loss.
    Returns plain lists; the collator turns them into tensors.
    """
    width = max(len(f["input_ids"]) for f in features)

    def pad(seq, value):
        return list(seq) + [value] * (width - len(seq))

    return {
        "input_ids": [pad(f["input_ids"], pad_id) for f in features],
        "attention_mask": [pad(f["attention_mask"], 0) for f in features],
        "labels": [pad(f["labels"], -100) for f in features],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    p.add_argument("--pairs", default=None, help="JSONL from `python -m codetune.data`; built on the fly if omitted.")
    p.add_argument("--out", default="outputs/lora")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--eval-fraction", type=float, default=0.1)
    p.add_argument("--load-in-4bit", action="store_true", help="QLoRA: 4-bit NF4 base weights for smaller GPUs.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    pairs = read_pairs(args.pairs) if args.pairs else load_mbpp_pairs(verify=True)
    train_pairs, eval_pairs = split_pairs(pairs, args.eval_fraction, args.seed)
    print(f"{len(train_pairs)} training pairs, {len(eval_pairs)} held out")

    def to_dataset(ps):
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
        # fp32 master weights + fp16 autocast: loading the weights in fp16 breaks the gradient scaler.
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

    def collate(features):
        return {k: torch.tensor(v) for k, v in pad_features(features, tokenizer.pad_token_id).items()}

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
        train_dataset=to_dataset(train_pairs),
        eval_dataset=to_dataset(eval_pairs),
        data_collator=collate,
    )
    trainer.train()

    out = Path(args.out)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    run = dict(vars(args), train_pairs=len(train_pairs), eval_pairs=len(eval_pairs),
               log_history=trainer.state.log_history)
    (out / "training_run.json").write_text(json.dumps(run, indent=2))
    print(f"Saved LoRA adapter to {out}")


if __name__ == "__main__":
    main()
