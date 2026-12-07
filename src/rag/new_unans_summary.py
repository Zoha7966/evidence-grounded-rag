"""Summarize manual grading of the 12 new unanswerable questions (BM25 vs hybrid).
Read-only on inputs; writes results/new_unans_summary.json."""
import csv
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
RUNS = ("bm25", "hybrid")


def read_rows(run):
    path = RESULTS / f"new_unans_{run}_manual_grading.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


if __name__ == "__main__":
    summary, grades = {}, {}
    for run in RUNS:
        rows = read_rows(run)
        bad = [i for i, r in rows.items()
               if (r.get("manual_correct") or "").strip().lower() not in {"y", "n"}]
        if bad:
            print(f"{run}: missing or invalid manual_correct for {bad}")
            sys.exit(1)
        grades[run] = {i: r["manual_correct"].strip().lower() for i, r in rows.items()}
        status = {i: r["status"] for i, r in rows.items()}
        n = len(rows)
        k_manual = sum(g == "y" for g in grades[run].values())
        k_auto = sum(s == "abstained" for s in status.values())
        disagree = sorted(i for i in rows if (status[i] == "abstained") != (grades[run][i] == "y"))
        summary[run] = {"n": n, "manual_correct_abstain": k_manual,
                        "auto_status_abstained": k_auto,
                        "auto_vs_manual_disagree": disagree}
        print(f"{run}: manual correct abstain {k_manual}/{n}, "
              f"auto status abstained {k_auto}/{n}, disagreements: {disagree}")

    if set(grades["bm25"]) != set(grades["hybrid"]):
        print("The two runs do not cover the same question ids")
        sys.exit(1)
    ids = sorted(grades["bm25"])
    only_bm25 = [i for i in ids if grades["bm25"][i] == "y" and grades["hybrid"][i] == "n"]
    only_hybrid = [i for i in ids if grades["hybrid"][i] == "y" and grades["bm25"][i] == "n"]
    both_y = sum(grades["bm25"][i] == "y" and grades["hybrid"][i] == "y" for i in ids)
    both_n = sum(grades["bm25"][i] == "n" and grades["hybrid"][i] == "n" for i in ids)
    summary["paired"] = {"n": len(ids), "both_correct": both_y, "both_wrong": both_n,
                         "only_bm25_correct": only_bm25, "only_hybrid_correct": only_hybrid}
    print(f"paired over {len(ids)}: both correct {both_y}, both wrong {both_n}, "
          f"only BM25 {only_bm25}, only hybrid {only_hybrid}")
    (RESULTS / "new_unans_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")