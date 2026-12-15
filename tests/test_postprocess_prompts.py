import pytest

from codetune.postprocess import truncate_completion
from codetune.prompts import FEW_SHOT_EXAMPLES, STRATEGIES, build_prompt


def test_truncates_at_the_next_top_level_definition():
    raw = "    return a + b\n\n\ndef unrelated():\n    pass\n"
    assert truncate_completion(raw) == "    return a + b"


def test_truncates_at_test_code():
    raw = "    return x * 2\n\nprint(double(3))\nassert double(2) == 4\n"
    assert truncate_completion(raw) == "    return x * 2"


def test_keeps_nested_functions():
    raw = "    def helper(y):\n        return y + 1\n    return helper(x)\n"
    assert truncate_completion(raw) == raw.rstrip()


def test_every_strategy_ends_with_the_problem():
    problem = 'def f(x):\n    """Double x."""\n'
    for s in STRATEGIES:
        assert build_prompt(problem, s).endswith(problem)


def test_few_shot_examples_are_valid_and_correct_python():
    namespace = {}
    exec(FEW_SHOT_EXAMPLES, namespace)
    assert namespace["running_max"]([1, 3, 2, 5, 4]) == [1, 3, 3, 5, 5]
    assert namespace["is_isogram"]("Dermatoglyphics") and not namespace["is_isogram"]("hello")


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        build_prompt("x", "chain_of_thought")
