import json

from codetune.data import Pair, mbpp_to_pair, pair_passes, read_pairs, save_pairs, tokenize_pair

# Rows shaped like MBPP's (text, code, test_list), including its quirks:
# Windows line endings, tabs, helper functions and imports before the target.
ROWS = [
    (
        "Write a function to find the shared elements from the given two lists.",
        "def similar_elements(test_tup1, test_tup2):\r\n  res = tuple(set(test_tup1) & set(test_tup2))\r\n  return (res) ",
        ["assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))",
         "assert set(similar_elements((1, 2, 3, 4),(5, 4, 3, 7))) == set((3, 4))"],
    ),
    (
        "Write a python function to identify non-prime numbers.",
        "import math\ndef is_not_prime(n):\n\tresult = False\n\tfor i in range(2,int(math.sqrt(n)) + 1):\n\t\tif n % i == 0:\n\t\t\tresult = True\n\treturn result",
        ["assert is_not_prime(2) == False", "assert is_not_prime(10) == True", "assert is_not_prime(35) == True"],
    ),
    (
        "Write a function to count the number of vowels.",
        "def helper(c):\n    return c in 'aeiou'\n\ndef count_vowels(s):\n    '''old docstring'''\n    return sum(helper(c) for c in s)",
        ["assert count_vowels('hello') == 2", "assert count_vowels('xyz') == 0"],
    ),
]


def test_rows_convert_to_humaneval_shape_and_still_pass():
    for i, (text, code, tests) in enumerate(ROWS):
        pair = mbpp_to_pair(i, text, code, tests)
        assert pair is not None
        assert pair.prompt.rstrip().endswith('"""')
        assert text in pair.prompt
        assert "def " not in pair.completion.split("\n")[0]  # completion starts inside the body
        assert pair_passes(pair, tests), pair.prompt + pair.completion


def test_helpers_and_imports_stay_in_the_prompt():
    pair = mbpp_to_pair(1, *ROWS[1])
    assert pair.prompt.startswith("import math")
    pair = mbpp_to_pair(2, *ROWS[2])
    assert "def helper" in pair.prompt and "old docstring" not in pair.prompt + pair.completion


def test_broken_or_one_line_code_is_skipped():
    assert mbpp_to_pair(9, "x", "def f(:\n  pass", ["assert f() == 1"]) is None
    assert mbpp_to_pair(9, "x", "def f(x): return x", ["assert f(1) == 1"]) is None


def test_wrong_completion_is_rejected_by_verification():
    pair = mbpp_to_pair(0, *ROWS[0])
    bad = Pair(pair.task_id, pair.prompt, "    return ()\n")
    assert not pair_passes(bad, ROWS[0][2])


class CharTokenizer:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_loss_is_masked_to_the_completion():
    ex = tokenize_pair(CharTokenizer(), Pair(0, "ab", "cd"))
    assert ex["input_ids"] == [97, 98, 99, 100, 0]
    assert ex["labels"] == [-100, -100, 99, 100, 0]
    assert ex["attention_mask"] == [1] * 5


def test_truncation_keeps_ids_and_labels_aligned():
    ex = tokenize_pair(CharTokenizer(), Pair(0, "abc", "defg"), max_length=5)
    assert len(ex["input_ids"]) == len(ex["labels"]) == 5


def test_saved_pairs_round_trip_as_jsonl(tmp_path):
    pairs = [mbpp_to_pair(i, *row) for i, row in enumerate(ROWS)]
    out = tmp_path / "sub" / "pairs.jsonl"
    save_pairs(pairs, str(out))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [Pair(**r) for r in rows] == pairs
    assert read_pairs(str(out)) == pairs
