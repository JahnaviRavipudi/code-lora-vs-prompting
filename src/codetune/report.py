"""Build the README results table from the run files in results/.

    python -m codetune.report                  # print the table
    python -m codetune.report --update-readme  # write it into README.md

Each row is one setup (a prompting strategy, or a LoRA adapter). Greedy runs
(one sample at temperature 0) fill the first column; sampled runs (several
samples at temperature > 0) fill pass@1 and pass@10. When a setup has more than
one run of a kind, the newest file wins. Runs on a subset of HumanEval
(--limit) are left out unless --include-partial is given, because their
numbers aren't comparable with full runs.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HUMANEVAL_SIZE = 164
SETUP_ORDER = ["Zero-shot", "Few-shot", "Guided"]
START, END = "<!-- results:start -->", "<!-- results:end -->"


def load_summaries(results_dir: str | Path) -> list[dict]:
    """Run summaries from results/*.json, oldest file first."""
    paths = sorted(Path(results_dir).glob("*.json"), key=lambda p: p.stat().st_mtime)
    summaries = []
    for path in paths:
        try:
            summary = json.loads(path.read_text()).get("summary")
        except (json.JSONDecodeError, AttributeError):
            continue
        if summary:
            summaries.append(summary)
    return summaries


def setup_name(summary: dict) -> str:
    strategy = summary.get("strategy", "zero_shot").replace("_", "-").capitalize()
    if summary.get("adapter"):
        return "LoRA" if strategy == "Zero-shot" else f"LoRA + {strategy.lower()}"
    return strategy


def build_rows(summaries: list[dict], include_partial: bool = False) -> dict[str, dict]:
    """setup -> {"greedy": pass@1, "sampled_1": pass@1, "sampled_10": pass@10}."""
    rows: dict[str, dict] = {}
    for s in summaries:
        if not include_partial and s.get("problems", HUMANEVAL_SIZE) < HUMANEVAL_SIZE:
            continue
        row = rows.setdefault(setup_name(s), {})
        if s.get("n_samples", 1) == 1 and s.get("temperature", 0.0) == 0.0:
            if "pass@1" in s:
                row["greedy"] = s["pass@1"]
        elif s.get("n_samples", 1) > 1:
            if "pass@1" in s:
                row["sampled_1"] = s["pass@1"]
            if "pass@10" in s:
                row["sampled_10"] = s["pass@10"]
    return rows


def _pct(value) -> str:
    return "" if value is None else f"{value * 100:.1f}%"


def _row(name: str, cells: list[str]) -> str:
    return "|".join(["", f" {name} "] + [f" {c} " if c else " " for c in cells] + [""])


def to_markdown(rows: dict[str, dict]) -> str:
    order = SETUP_ORDER + sorted(k for k in rows if k not in SETUP_ORDER)
    lines = [
        "| Setup | pass@1 (greedy) | pass@1 (T=0.8, n=10) | pass@10 |",
        "|---|---|---|---|",
    ]
    for name in order:
        if name not in rows and name not in SETUP_ORDER:
            continue
        r = rows.get(name, {})
        lines.append(_row(name, [_pct(r.get(c)) for c in ("greedy", "sampled_1", "sampled_10")]))
    if "LoRA" not in rows:
        lines.append("| LoRA | | | |")
    return "\n".join(lines)


def update_readme(readme: str | Path, table: str) -> bool:
    """Replace the text between the results markers; returns False if they're missing."""
    path = Path(readme)
    text = path.read_text()
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        return False
    path.write_text(pattern.sub(lambda _: f"{START}\n{table}\n{END}", text, count=1))
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", nargs="?", default="results")
    ap.add_argument("--include-partial", action="store_true", help="also use runs on a subset of HumanEval")
    ap.add_argument("--update-readme", nargs="?", const="README.md", default=None, metavar="PATH")
    args = ap.parse_args(argv)

    table = to_markdown(build_rows(load_summaries(args.results_dir), args.include_partial))
    print(table)
    if args.update_readme:
        if update_readme(args.update_readme, table):
            print(f"\nUpdated {args.update_readme}")
        else:
            raise SystemExit(f"No {START} ... {END} markers in {args.update_readme}")


if __name__ == "__main__":
    main()
