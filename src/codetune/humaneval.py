"""HumanEval (Chen et al., 2021): 164 Python problems, each a signature + docstring."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Problem:
    task_id: str
    prompt: str
    entry_point: str
    test: str
    canonical_solution: str = ""


def load_humaneval(limit: int | None = None) -> list[Problem]:
    from datasets import load_dataset  # imported here so the rest works without it

    ds = load_dataset("openai/openai_humaneval", split="test")
    problems = [
        Problem(r["task_id"], r["prompt"], r["entry_point"], r["test"], r["canonical_solution"])
        for r in ds
    ]
    return problems[:limit] if limit else problems


def build_program(problem: Problem, completion: str) -> str:
    """Prompt + completion + the problem's tests, ending with a call to check()."""
    return (
        problem.prompt
        + completion
        + "\n\n"
        + problem.test
        + "\n\n"
        + f"check({problem.entry_point})\n"
    )
