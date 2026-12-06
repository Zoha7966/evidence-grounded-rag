"""Combine BM25 manual grades (identical answers) with hybrid grades for differing answers.
Read-only on inputs; writes results/manual_summary_hybrid.json."""
import csv
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
VALID = {"y", "partial", "n"}


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    bm25 = {}
    for p in sorted(RESULTS.glob("gen_bm25_manual_grading*.csv")):
        for r in read_rows(p):
            bm25[r["id"]] = r
    diff = {r["id"]: (r.get("hybrid_manual_correct") or "").strip().lower()
            for r in read_rows(RESULTS / "hybrid_grading_diff.csv")}

    bad = [i for i, g in diff.items() if g not in VALID]
    if bad:
        print("Missing or invalid hybrid grades for:", bad)
        sys.exit(1)

    counts = {"answerable": {"y": 0, "partial": 0, "n": 0},
              "unanswerable": {"y": 0, "n": 0}}
    for i, r in bm25.items():
        grade = diff.get(i, (r.get("manual_correct") or "").strip().lower())
        # the "rest" CSV has no answerable column; all its rows are answerable
        group = "answerable" if r.get("answerable", "true").strip().lower() == "true" else "unanswerable"
        if grade not in counts[group]:
            print("Unexpected grade", repr(grade), "for", i, "in", group)
            sys.exit(1)
        counts[group][grade] += 1

    na = sum(counts["answerable"].values())
    nu = sum(counts["unanswerable"].values())
    out = {"n_answerable": na, "n_unanswerable": nu, "counts": counts,
           "graded_fresh_for_hybrid": sorted(diff), "inherited_from_bm25": na + nu - len(diff)}
    (RESULTS / "manual_summary_hybrid.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    a, u = counts["answerable"], counts["unanswerable"]
    print(f"Hybrid answerable: correct {a['y']}/{na}, partial {a['partial']}/{na}, wrong {a['n']}/{na}")
    print(f"Hybrid unanswerable: correct abstain {u['y']}/{nu}, false answer {u['n']}/{nu}")
    print("graded fresh:", len(diff), "| inherited from BM25:", na + nu - len(diff))