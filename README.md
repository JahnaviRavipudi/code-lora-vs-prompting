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

## Training data (MBPP)

The LoRA adapter will be trained on MBPP, reshaped to look like HumanEval so the model learns the same task: continue a function from its signature and docstring.

- Each MBPP row becomes a **prompt** (imports and helpers, the signature, and a docstring built from the task text plus one example call) and a **completion** (the reference body).
- Every pair is run against the row's own tests and kept only if it still passes, so a conversion mistake can't turn into training data.
- Only the train, validation and prompt splits are used. MBPP's test split stays untouched.
- Rows that can't be split cleanly (syntax errors, one-line functions) are skipped and counted.

```bash
pip install -e ".[gpu]"
python -m codetune.data --out data/mbpp_pairs.jsonl
```

This prints how many rows each split kept or dropped and writes the pairs as JSON lines. `tokenize_pair` masks the loss to the completion, so the model is only trained on the code it has to write.

## LoRA training

`codetune.train` fine-tunes a LoRA adapter on the MBPP pairs: rank 16, alpha 32, on every attention and MLP projection, which is under 1% of the model's weights. The loss covers only the completion tokens, and 10% of the pairs are held out to track validation loss each epoch.

```bash
python -m codetune.data --out data/mbpp_pairs.jsonl
python -m codetune.train --model Qwen/Qwen2.5-Coder-1.5B --pairs data/mbpp_pairs.jsonl --out outputs/lora
python -m codetune.evaluate --model Qwen/Qwen2.5-Coder-1.5B --adapter outputs/lora
```

The base model stays in fp32 with fp16 autocast and gradient checkpointing, which fits a free Colab T4. Add `--load-in-4bit` for QLoRA on smaller GPUs. The adapter is saved with `training_run.json`, which records the settings and the loss curve.

## Results

Not run yet. [`notebooks/colab_lora_vs_prompting.ipynb`](notebooks/colab_lora_vs_prompting.ipynb) does the whole thing on a free Colab T4: the three baselines, the MBPP data, LoRA training, scoring the adapter, and this table plus a training-loss plot.

<!-- results:start -->
| Setup | pass@1 (greedy) | pass@1 (T=0.8, n=10) | pass@10 |
|---|---|---|---|
| Zero-shot | | | |
| Few-shot | | | |
| Guided | | | |
| LoRA | | | |
<!-- results:end -->

`python -m codetune.report --update-readme` rebuilds this table from the files in `results/`. It only uses runs on all 164 HumanEval problems, so a quick `--limit` run never ends up next to a full one.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests cover the pass@k estimator against the combinatorial formula, the execution harness (pass, failure, syntax error, infinite loop, isolation between runs), post-processing, the prompt strategies, scoring end to end, the MBPP conversion and loss masking, the training helpers (padding, held-out split), and the results table. They run on every push and pull request and need no GPU.

## Layout

```
src/codetune/
├── metrics.py      # unbiased pass@k
├── execution.py    # run code + tests in a limited subprocess
├── humaneval.py    # load problems, assemble the program to run
├── prompts.py      # zero_shot / few_shot / guided
├── postprocess.py  # trim continuations to the function body
├── generate.py     # HF model loading (+ LoRA adapter), batched sampling
├── data.py         # MBPP -> HumanEval-style training pairs, verified
├── train.py        # LoRA fine-tuning with completion-only loss
├── report.py       # results/*.json -> the README table
└── evaluate.py     # CLI: generate, execute, score, save
```
