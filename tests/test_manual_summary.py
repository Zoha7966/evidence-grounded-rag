import pytest
import json
import csv
from pathlib import Path
from src.rag.manual_summary import run_summary

def test_manual_summary(tmp_path):
    # Create temp files
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    json_f = results_dir / "gen_bm25.json"
    csv1 = results_dir / "gen_bm25_manual_grading.csv"
    csv2 = results_dir / "gen_bm25_manual_grading_rest.csv"

    # Data
    data = {
        "per_question": [
            {"id": "q1", "answerable": True, "status": "answered", "is_correct_proxy": True, "gold_in_top5": True},
            {"id": "q2", "answerable": False, "status": "abstained", "is_correct_proxy": None, "gold_in_top5": None}
        ]
    }
    json_f.write_text(json.dumps(data))

    with open(csv1, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "manual_correct", "manual_supported"])
        writer.writerow(["q1", "y", "y"])

    with open(csv2, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "manual_correct", "manual_supported"])
        writer.writerow(["q2", "y", "n"])

    # Run
    run_summary(json_f, [csv1, csv2], out_dir=results_dir)

    assert (results_dir / "manual_summary_bm25.json").exists()
