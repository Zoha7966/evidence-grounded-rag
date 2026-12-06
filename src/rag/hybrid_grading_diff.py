"""List questions where hybrid and BM25 differ (status or answer text), for manual grading.
Read-only on inputs; writes results/hybrid_grading_diff.csv. Correctness only."""
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"


def load_records(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = next((v for v in data.values()
                     if isinstance(v, list) and v and isinstance(v[0], dict)), [])
    return data


def same_text(a, b):
    clean = lambda t: " ".join((t or "").lower().split()).strip(" .")
    return clean(a) == clean(b)


def bm25_manual_grades():
    grades = {}
    for p in RESULTS.glob("gen_bm25_manual_grading*.csv"):
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                grades[r["id"]] = r.get("manual_correct", "")
    return grades


if __name__ == "__main__":
    bm25 = {r["id"]: r for r in load_records(RESULTS / "gen_bm25_rescored_v3.json")}
    hyb = {r["id"]: r for r in load_records(RESULTS / "gen_hybrid_rescored_v3.json")}
    grades = bm25_manual_grades()
    common = [i for i in hyb if i in bm25]
    rows = []
    for i in common:
        b, h = bm25[i], hyb[i]
        if h.get("status") != b.get("status") or not same_text(h.get("parsed_answer"), b.get("parsed_answer")):
            rows.append({
                "id": i, "answerable": h.get("answerable"), "question": h.get("question"),
                "expected_answer": h.get("expected_answer"),
                "bm25_answer": b.get("parsed_answer"), "bm25_status": b.get("status"),
                "bm25_manual_correct": grades.get(i, ""),
                "hybrid_answer": h.get("parsed_answer"), "hybrid_status": h.get("status"),
                "hybrid_manual_correct": "", "notes": "",
            })
    out = RESULTS / "hybrid_grading_diff.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}/{len(common)} questions differ; ids in only one file: "
          f"{len(set(bm25) ^ set(hyb))}")
    for r in rows:
        print(r["id"], "| exp:", r["expected_answer"], "| bm25:", r["bm25_answer"],
              "| hyb:", r["hybrid_answer"], "|", r["bm25_status"], "->", r["hybrid_status"])