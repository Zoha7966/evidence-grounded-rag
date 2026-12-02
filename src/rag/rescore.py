import json
from pathlib import Path
import sys
import os

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rag.scoring import check_answer_correct

def rescore_file(name: str):
    # Read from _rescored if it exists, otherwise base
    path = Path("results") / f"gen_{name}_rescored.json"
    if not path.exists():
        path = Path("results") / f"gen_{name}.json"

    if not path.exists():
        print(f"File not found: {path}")
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    per_question = data["per_question"]

    # v2 was from last run. v3 is new.
    v2_correct = 0
    v3_correct = 0
    answerable_count = 0
    changed_ids = []

    for q in per_question:
        expected = q.get("expected_answer")
        parsed = q.get("parsed_answer")
        answerable = q.get("answerable")

        # Copy existing v1, v2 if they exist
        v1 = q.get("is_correct_proxy_v1")
        if v1 is None:
            # If missing, assume current is_correct_proxy is original
            v1 = q.get("is_correct_proxy")
            q["is_correct_proxy_v1"] = v1

        v2 = q.get("is_correct_proxy_v2")
        if v2 is None:
            v2 = q.get("is_correct_proxy")
            q["is_correct_proxy_v2"] = v2

        if v2 is True:
            v2_correct += 1

        if answerable:
            answerable_count += 1
            # Recompute new proxy (v3)
            v3 = check_answer_correct(expected, parsed)
            q["is_correct_proxy_v3"] = v3
            q["is_correct_proxy"] = v3

            if v3 is True:
                v3_correct += 1

            if v2 != v3:
                changed_ids.append(q["id"])
        else:
            q["is_correct_proxy_v3"] = None
            q["is_correct_proxy"] = None

    # Summary
    print(f"\n--- Rescoring summary for {name} ---")
    print(f"v2 correct proxy (previous): {v2_correct}/{answerable_count}")
    print(f"v3 correct proxy (current): {v3_correct}/{answerable_count}")
    print(f"Changed IDs (v2 vs v3): {changed_ids}")

    # Write output
    out_path = Path("results") / f"gen_{name}_rescored_v3.json"
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved to {out_path}")

if __name__ == "__main__":
    for name in ["bm25", "hybrid"]:
        rescore_file(name)
