"""Prompting strategies compared against LoRA fine-tuning.

All strategies end with the HumanEval prompt itself, so the model continues
with the function body and the same post-processing applies to every one.
"""
from __future__ import annotations

# Two short worked examples in HumanEval's own format (signature, docstring
# with doctests, body). They are written for this project, not taken from
# HumanEval, so they do not leak test problems.
FEW_SHOT_EXAMPLES = '''from typing import List


def running_max(numbers: List[int]) -> List[int]:
    """Return a list where each element is the largest value seen so far.
    >>> running_max([1, 3, 2, 5, 4])
    [1, 3, 3, 5, 5]
    >>> running_max([])
    []
    """
    result = []
    best = None
    for x in numbers:
        best = x if best is None else max(best, x)
        result.append(best)
    return result


def is_isogram(word: str) -> bool:
    """Return True if no letter appears more than once, ignoring case.
    >>> is_isogram("Dermatoglyphics")
    True
    >>> is_isogram("hello")
    False
    """
    letters = [c.lower() for c in word if c.isalpha()]
    return len(letters) == len(set(letters))


'''

GUIDANCE = (
    "# Complete the function below. Read the docstring and examples carefully,\n"
    "# handle edge cases such as empty inputs, and return the result instead of printing it.\n\n"
)

STRATEGIES = ("zero_shot", "few_shot", "guided")


def build_prompt(problem_prompt: str, strategy: str = "zero_shot") -> str:
    if strategy == "zero_shot":
        return problem_prompt
    if strategy == "few_shot":
        return FEW_SHOT_EXAMPLES + problem_prompt
    if strategy == "guided":
        return GUIDANCE + problem_prompt
    raise ValueError(f"Unknown strategy {strategy!r}; choose from {STRATEGIES}.")
