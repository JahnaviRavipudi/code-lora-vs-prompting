import json
import os

from codetune.report import END, START, build_rows, load_summaries, setup_name, to_markdown, update_readme


def run(strategy="zero_shot", adapter=None, n=1, t=0.0, problems=164, **scores):
    return {"strategy": strategy, "adapter": adapter, "n_samples": n, "temperature": t, "problems": problems, **scores}


def test_setup_names():
    assert setup_name(run("few_shot")) == "Few-shot"
    assert setup_name(run(adapter="outputs/lora")) == "LoRA"
    assert setup_name(run("guided", adapter="outputs/lora")) == "LoRA + guided"


def test_greedy_and_sampled_runs_fill_their_own_columns():
    rows = build_rows([
        run("zero_shot", **{"pass@1": 0.4512}),
        run("zero_shot", n=10, t=0.8, **{"pass@1": 0.41, "pass@10": 0.7}),
        run(adapter="outputs/lora", **{"pass@1": 0.5}),
    ])
    assert rows["Zero-shot"] == {"greedy": 0.4512, "sampled_1": 0.41, "sampled_10": 0.7}
    table = to_markdown(rows)
    assert "| Zero-shot | 45.1% | 41.0% | 70.0% |" in table
    assert "| Few-shot | | | |" in table
    assert "| LoRA | 50.0% | | |" in table


def test_partial_runs_are_left_out_unless_asked():
    runs = [run(problems=20, **{"pass@1": 0.9})]
    assert build_rows(runs) == {}
    assert build_rows(runs, include_partial=True)["Zero-shot"]["greedy"] == 0.9


def test_newest_file_wins_and_bad_files_are_skipped(tmp_path):
    old, new = tmp_path / "a.json", tmp_path / "b.json"
    old.write_text(json.dumps({"summary": run(**{"pass@1": 0.1})}))
    new.write_text(json.dumps({"summary": run(**{"pass@1": 0.2})}))
    os.utime(old, (1, 1))
    (tmp_path / "broken.json").write_text("{not json")
    rows = build_rows(load_summaries(tmp_path))
    assert rows["Zero-shot"]["greedy"] == 0.2


def test_readme_table_is_replaced_between_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold table\n{END}\noutro\n")
    assert update_readme(readme, "| new |")
    assert readme.read_text() == f"intro\n{START}\n| new |\n{END}\noutro\n"
    (tmp_path / "plain.md").write_text("no markers")
    assert not update_readme(tmp_path / "plain.md", "| new |")
