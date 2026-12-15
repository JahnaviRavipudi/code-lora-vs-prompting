"""Collect results/*.json into the Markdown table used in the README.

    python -m codetune.report results
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def collect(results_dir: str | Path) -> list[dict]:
    rows = []
    for path in sorted(Path(results_dir).glob("*.json")):
        summary = json.loads(path.read_text()).get("summary")
        if summary:
            rows.append(summary)
    return rows


def to_markdown(rows: list[dict]) -> str:
    ks = sorted({k for r in rows for k in r if k.startswith("pass@")}, key=lambda k: int(k[5:]))
    header = "| Setup | Samples | Temperature | " + " | ".join(ks) + " |"
    lines = [header, "|" + "---|" * (3 + len(ks))]
    for r in rows:
        setup = "LoRA" if r.get("adapter") else r.get("strategy", "?").replace("_", "-")
        cells = [f"{r[k] * 100:.1f}%" if k in r else "" for k in ks]
        lines.append(f"| {setup} | {r['n_samples']} | {r['temperature']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(to_markdown(collect(sys.argv[1] if len(sys.argv) > 1 else "results")))
