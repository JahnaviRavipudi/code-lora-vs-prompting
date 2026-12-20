from codetune.evaluate import run_name, score_completions, summarize
from codetune.humaneval import Problem

P1 = Problem("Demo/0", 'def add(a, b):\n    """Return a + b."""\n', "add",
             "def check(candidate):\n    assert candidate(2, 3) == 5\n")
P2 = Problem("Demo/1", 'def neg(a):\n    """Return -a."""\n', "neg",
             "def check(candidate):\n    assert candidate(4) == -4\n")


def test_scores_and_summary():
    completions = [["    return a + b", "    return a * b"], ["    return a", "    return 0 - a"]]
    records = score_completions([P1, P2], completions)
    assert [(r["n"], r["c"]) for r in records] == [(2, 1), (2, 1)]
    assert summarize(records, [1, 2]) == {"pass@1": 0.5, "pass@2": 1.0}


def test_summary_skips_k_above_samples():
    records = score_completions([P1], [["    return a + b"]])
    assert summarize(records, [1, 10]) == {"pass@1": 1.0}


def test_run_names_dont_collide():
    base = run_name("Qwen/Qwen2.5-Coder-1.5B", "zero_shot", None, 1, 0.0)
    assert base == "Qwen2.5-Coder-1.5B_zero_shot_n1_t0.0"
    lora = run_name("Qwen/Qwen2.5-Coder-1.5B", "zero_shot", "outputs/lora", 1, 0.0)
    lora_few = run_name("Qwen/Qwen2.5-Coder-1.5B", "few_shot", "outputs/lora", 1, 0.0)
    quick = run_name("Qwen/Qwen2.5-Coder-1.5B", "zero_shot", None, 1, 0.0, limit=20)
    assert len({base, lora, lora_few, quick}) == 4
    assert quick.endswith("_limit20")
