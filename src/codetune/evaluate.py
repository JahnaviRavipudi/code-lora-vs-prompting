"""Evaluate a model (and prompting strategy or LoRA adapter) on HumanEval.

Example:
    python -m codetune.evaluate --model Qwen/Qwen2.5-Coder-1.5B --strategy few_shot
    python -m codetune.evaluate --model Qwen/Qwen2.5-Coder-1.5B --adapter outputs/lora \\
        --n-samples 10 --temperature 0.8 --k 1 10
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .execution import run_program
from .humaneval import Problem, build_program, load_humaneval
from .metrics import mean_pass_at_k
from .postprocess import truncate_completion
from .prompts import STRATEGIES, build_prompt


def score_completions(
    problems: list[Problem], completions: list[list[str]], timeout: float = 10.0, workers: int = 4
) -> list[dict]:
    """Run every completion against its problem's tests. Returns one record per problem."""
    jobs = [(p, c) for p, cs in zip(problems, completions) for c in cs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda pc: run_program(build_program(pc[0], pc[1]), timeout), jobs))

    records, i = [], 0
    for p, cs in zip(problems, completions):
        rs = results[i : i + len(cs)]
        i += len(cs)
        records.append(
            {
                "task_id": p.task_id,
                "n": len(cs),
                "c": sum(r.passed for r in rs),
                "statuses": [r.status for r in rs],
                "completions": cs,
            }
        )
    return records


def summarize(records: list[dict], ks: list[int]) -> dict:
    n_min = min(r["n"] for r in records)
    return {
        f"pass@{k}": round(mean_pass_at_k([(r["n"], r["c"]) for r in records], k), 4)
        for k in ks
        if k <= n_min
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    parser.add_argument("--adapter", default=None, help="Path or Hub id of a LoRA adapter.")
    parser.add_argument("--strategy", default="zero_shot", choices=STRATEGIES)
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--k", type=int, nargs="+", default=[1])
    parser.add_argument("--limit", type=int, default=None, help="Only the first N problems (for quick runs).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    from .generate import GenerationConfig, generate, load_model

    problems = load_humaneval(args.limit)
    model, tokenizer = load_model(args.model, args.adapter, args.load_in_4bit)
    cfg = GenerationConfig(n_samples=args.n_samples, temperature=args.temperature, batch_size=args.batch_size)

    start = time.time()
    prompts = [build_prompt(p.prompt, args.strategy) for p in problems]
    raw = generate(model, tokenizer, prompts, cfg)
    completions = [[truncate_completion(t) for t in ts] for ts in raw]
    records = score_completions(problems, completions)
    scores = summarize(records, args.k)

    run_name = f"{Path(args.model).name}_{'lora' if args.adapter else args.strategy}_n{args.n_samples}_t{args.temperature}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run": run_name,
        "model": args.model,
        "adapter": args.adapter,
        "strategy": args.strategy,
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "problems": len(problems),
        "seconds": round(time.time() - start, 1),
        **scores,
    }
    (out_dir / f"{run_name}.json").write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
