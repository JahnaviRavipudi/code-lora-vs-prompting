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

## LoRA training

`codetune.train` fine-tunes a LoRA adapter (rank 16, alpha 32, on all attention and MLP projections) on MBPP's train, validation and prompt splits. MBPP's test split is never touched.

Each MBPP row is rewritten into HumanEval's shape, so training matches the evaluation task: the prompt is the imports and helpers, the function signature and a docstring built from the task text plus one example call; the completion is the reference function body. A pair is kept only if prompt + completion still passes all of its tests, so a conversion mistake can't turn into training data. The loss is computed on the completion tokens only.

```bash
python -m codetune.train --model Qwen/Qwen2.5-Coder-1.5B --out outputs/lora
python -m codetune.evaluate --model Qwen/Qwen2.5-Coder-1.5B --adapter outputs/lora
python -m codetune.report results   # prints the results table
```

Add `--load-in-4bit` to train QLoRA-style on smaller GPUs.

## Run it on Colab

[`notebooks/colab_lora_vs_prompting.ipynb`](notebooks/colab_lora_vs_prompting.ipynb) runs the baselines, trains the adapter, scores it, plots the training curve and builds the table, on a free T4.

## Results

To be filled in from the Colab run.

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

The tests cover the MBPP conversion (including Windows line endings, tabs, helper functions and stray docstrings), completion-only loss masking, the results table, the pass@k estimator against the combinatorial formula, the execution harness (pass, failure, syntax error, infinite loop, isolation between runs), post-processing, the prompt strategies, and scoring end to end. They run on every push and pull request and need no GPU.

## Layout

```
src/codetune/
├── metrics.py      # unbiased pass@k
├── execution.py    # run code + tests in a limited subprocess
├── humaneval.py    # load problems, assemble the program to run
├── prompts.py      # zero_shot / few_shot / guided
├── postprocess.py  # trim continuations to the function body
├── generate.py     # HF model loading (+ LoRA adapter), batched sampling
├── evaluate.py     # CLI: generate, execute, score, save
├── data.py         # MBPP -> HumanEval-style pairs, verified by running their tests
├── train.py        # CLI: LoRA fine-tuning with PEFT + Trainer
└── report.py       # results/*.json -> Markdown table
notebooks/
└── colab_lora_vs_prompting.ipynb
```
