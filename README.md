# LoRA fine-tuning vs prompting for code

[![tests](https://github.com/JahnaviRavipudi/code-lora-vs-prompting/actions/workflows/tests.yml/badge.svg)](https://github.com/JahnaviRavipudi/code-lora-vs-prompting/actions/workflows/tests.yml)

How far can you push a small code model (Qwen2.5-Coder-1.5B) with prompting alone, and how much does a cheap LoRA fine-tune add on top? This project measures both on HumanEval with pass@k, on a single free Colab GPU.

## Why

Earlier I ran prompt-engineering experiments on DeepSeekCoder-6.7B. Prompting is free to try, but its gains are hard to predict. LoRA trains less than 1% of the weights and fits on a T4. This repo compares the two on the same harness, so the numbers are directly comparable.

## How it works

1. **Prompt** the model with one of three strategies (`zero_shot`, `few_shot` with two hand-written examples, `guided` with short instructions). Every strategy ends with the HumanEval prompt, so the model continues with the function body.
2. **Generate** one greedy sample (pass@1) or several sampled ones (pass@1 and pass@10).
3. **Post-process**: cut the continuation at the next top-level `def`, `class`, `print(`, test code or comment.
4. **Execute** prompt + completion + the problem's unit tests in a fresh Python process with a timeout and memory/CPU limits.
5. **Score** with the unbiased pass@k estimator from Chen et al. (2021).

## Quick start

```bash
pip install -e ".[gpu,dev]"
python -m codetune.evaluate --model Qwen/Qwen2.5-Coder-1.5B --strategy zero_shot
python -m codetune.evaluate --model Qwen/Qwen2.5-Coder-1.5B --strategy few_shot
python -m codetune.evaluate --model Qwen/Qwen2.5-Coder-1.5B --n-samples 10 --temperature 0.8 --k 1 10
```

Each run prints a summary and writes per-problem records to `results/<run>.json`. Use `--limit 20` for a quick check.

Generated code is untrusted. The harness limits time, memory and CPU, but it is not a security sandbox, so run evaluations in a throwaway environment such as Colab.

## Results

Coming next: LoRA training on MBPP and a Colab notebook that fills in this table.

| Setup | pass@1 (greedy) | pass@1 (T=0.8, n=10) | pass@10 |
|---|---|---|---|
| Zero-shot | | | |
| Few-shot | | | |
| Guided | | | |
| LoRA | | | |

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests cover the pass@k estimator against the combinatorial formula, the execution harness (pass, failure, syntax error, infinite loop, isolation between runs), post-processing, the prompt strategies, and scoring end to end. They run on every push and pull request and need no GPU.

## Layout

```
src/codetune/
├── metrics.py      # unbiased pass@k
├── execution.py    # run code + tests in a limited subprocess
├── humaneval.py    # load problems, assemble the program to run
├── prompts.py      # zero_shot / few_shot / guided
├── postprocess.py  # trim continuations to the function body
├── generate.py     # HF model loading (+ LoRA adapter), batched sampling
└── evaluate.py     # CLI: generate, execute, score, save
```
