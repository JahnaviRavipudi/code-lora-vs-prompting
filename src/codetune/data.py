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

import ast
import re
import textwrap
from dataclasses import dataclass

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


def load_mbpp_pairs(verify: bool = True) -> list[Pair]:
    from datasets import load_dataset

    pairs = []
    for split in TRAIN_SPLITS:
        for row in load_dataset("google-research-datasets/mbpp", "full", split=split):
            pair = mbpp_to_pair(row["task_id"], row["text"], row["code"], row["test_list"])
            if pair is None:
                continue
            if verify and not pair_passes(pair, row["test_list"], row.get("test_setup_code", "")):
                continue
            pairs.append(pair)
    return pairs


def tokenize_pair(tokenizer, pair: Pair, max_length: int = 512) -> dict:
    """Token ids for prompt + completion, with the loss masked to the completion only."""
    prompt_ids = tokenizer(pair.prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(pair.completion, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None:
        completion_ids = completion_ids + [tokenizer.eos_token_id]
    input_ids = (prompt_ids + completion_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + completion_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}
