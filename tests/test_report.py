import json

from codetune.report import collect, to_markdown


def test_table_from_result_files(tmp_path):
    runs = [
        {"strategy": "zero_shot", "adapter": None, "n_samples": 1, "temperature": 0.0, "pass@1": 0.4512},
        {"strategy": "zero_shot", "adapter": "outputs/lora", "n_samples": 10, "temperature": 0.8,
         "pass@1": 0.5, "pass@10": 0.75},
    ]
    for i, s in enumerate(runs):
        (tmp_path / f"run{i}.json").write_text(json.dumps({"summary": s, "records": []}))
    table = to_markdown(collect(tmp_path))
    assert "| zero-shot | 1 | 0.0 | 45.1% |  |" in table
    assert "| LoRA | 10 | 0.8 | 50.0% | 75.0% |" in table
