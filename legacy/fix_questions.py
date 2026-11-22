"""One-off fixes for the ResNet draft questions.
Run from repo root:  python legacy/fix_questions.py data/eval/draft_questions.jsonl"""
import json
import sys
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit("Usage: python legacy/fix_questions.py data/eval/draft_questions.jsonl")

path = Path(sys.argv[1])
records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
out = []
for r in records:
    if r["id"] == "resn_005":
        print("removed resn_005")
        continue
    if r["id"] == "resn_002":
        r["question"] = r["question"].replace("top-5 error percentage", "error percentage")
        print("fixed resn_002:", r["question"])
    if r["id"] == "resn_007":
        r.update(
            question="In the ResNet paper, what single-model top-5 validation error does the 152-layer ResNet achieve on ImageNet?",
            type="single_fact",
            expected_answer="4.49%",
            evidence_span="Our 152-layer ResNet has a single-model top-5 validation error of 4.49%.",
            page=7,
        )
        print("replaced resn_007")
    out.append(r)
path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
print("records:", len(records), "->", len(out))