"""Turn MBPP into HumanEval-style training pairs for LoRA fine-tuning.

HumanEval gives the model a signature plus docstring and asks for the body.
MBPP gives a task description, a reference solution and three asserts. To
train on the same task shape, each MBPP row becomes:

    prompt     = imports/helpers + signature + docstring (task text + one example)
    completion = the reference function body

Only pairs whose prompt + completion still pass all of the row's tests are
kept, so a conversion mistake can never become training data. The MBPP test
split is never used, which keeps it free for evaluation.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import textwrap
from dataclasses import asdict, dataclass

from .execution import run_program

TRAIN_SPLITS = ("train", "validation", "prompt")


@dataclass
class Pair:
    task_id: int
    prompt: str
    completion: str


def _target_function(tree: ast.Module, first_test: str) -> ast.FunctionDef | None:
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    for f in reversed(funcs):
        if re.search(rf"\b{re.escape(f.name)}\s*\(", first_test):
            return f
    return funcs[-1] if funcs else None


def mbpp_to_pair(task_id: int, text: str, code: str, tests: list[str]) -> Pair | None:
    """Convert one MBPP row; returns None when the code can't be split cleanly."""
    code = code.replace("\r\n", "\n").expandtabs(4)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if not tests:
        return None
    fn = _target_function(tree, tests[0])
    if fn is None or not fn.body:
        return None

    lines = code.split("\n")
    body_nodes = fn.body
    # Drop an existing docstring; ours replaces it.
    if isinstance(body_nodes[0], ast.Expr) and isinstance(getattr(body_nodes[0], "value", None), ast.Constant) \
            and isinstance(body_nodes[0].value.value, str):
        body_nodes = body_nodes[1:]
        if not body_nodes:
            return None

    header = "\n".join(lines[: fn.lineno - 1]).rstrip()  # imports and helpers before the function
    signature = "\n".join(lines[fn.lineno - 1 : fn.body[0].lineno - 1])
    if not signature.rstrip().endswith(":"):  # one-line functions such as `def f(x): return x`
        return None
    body = "\n".join(lines[body_nodes[0].lineno - 1 : fn.end_lineno])
    indent = re.match(r"[ ]*", body).group(0) or "    "

    doc = f'{text.strip()}\nExample:\n>>> {tests[0].replace("assert ", "", 1).strip()}'
    docstring = textwrap.indent(f'"""{doc}\n"""', indent)
    prompt = (header + "\n\n\n" if header else "") + signature + "\n" + docstring + "\n"
    return Pair(task_id, prompt, body.rstrip() + "\n")


def pair_passes(pair: Pair, tests: list[str], setup: str = "", timeout: float = 10.0) -> bool:
    program = (setup + "\n" if setup else "") + pair.prompt + pair.completion + "\n\n" + "\n".join(tests) + "\n"
    return run_program(program, timeout).passed


def load_mbpp_pairs(verify: bool = True, stats: dict | None = None) -> list[Pair]:
    """All usable training pairs from MBPP's train, validation and prompt splits.

    If `stats` is given, it is filled with per-split counts of kept, unconvertible
    and failing rows, so the filtering can be reported rather than hidden.
    """
    from datasets import load_dataset

    pairs = []
    for split in TRAIN_SPLITS:
        counts = {"kept": 0, "unconvertible": 0, "failed_tests": 0}
        for row in load_dataset("google-research-datasets/mbpp", "full", split=split):
            pair = mbpp_to_pair(row["task_id"], row["text"], row["code"], row["test_list"])
            if pair is None:
                counts["unconvertible"] += 1
                continue
            if verify and not pair_passes(pair, row["test_list"], row.get("test_setup_code", "")):
                counts["failed_tests"] += 1
                continue
            counts["kept"] += 1
            pairs.append(pair)
        if stats is not None:
            stats[split] = counts
    return pairs


def save_pairs(pairs: list[Pair], path: str) -> None:
    """One JSON object per line: task_id, prompt, completion."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for p in pairs:
            f.write(json.dumps(asdict(p)) + "\n")


def read_pairs(path: str) -> list[Pair]:
    """Load pairs written by save_pairs (or `python -m codetune.data`)."""
    with open(path) as f:
        return [Pair(**json.loads(line)) for line in f if line.strip()]


def tokenize_pair(tokenizer, pair: Pair, max_length: int = 512) -> dict:
    """Token ids for prompt + completion, with the loss masked to the completion only."""
    prompt_ids = tokenizer(pair.prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(pair.completion, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None:
        completion_ids = completion_ids + [tokenizer.eos_token_id]
    input_ids = (prompt_ids + completion_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + completion_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the MBPP training set for LoRA fine-tuning.")
    ap.add_argument("--out", default="data/mbpp_pairs.jsonl")
    ap.add_argument("--no-verify", action="store_true", help="skip running each pair against its tests")
    args = ap.parse_args(argv)

    stats: dict = {}
    pairs = load_mbpp_pairs(verify=not args.no_verify, stats=stats)
    for split, c in stats.items():
        print(f"{split:<11} kept {c['kept']:>4}  unconvertible {c['unconvertible']:>3}  failed tests {c['failed_tests']:>3}")
    save_pairs(pairs, args.out)
    print(f"wrote {len(pairs)} pairs to {args.out}")


if __name__ == "__main__":
    main()
