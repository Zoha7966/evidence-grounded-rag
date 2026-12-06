"""Recompute the numeric proxy (v4) from saved generation results.
Read-only on inputs; prints a summary and writes results/proxy_v4_summary.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.scoring import check_answer_correct  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
STORED_KEYS = ("is_correct_proxy_v3", "is_correct_proxy_v2", "is_correct_proxy")


def load_records(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = next((v for v in data.values()
                     if isinstance(v, list) and v and isinstance(v[0], dict)), [])
    return data


def stored_value(rec):
    for key in STORED_KEYS:
        if key in rec:
            return key, bool(rec[key])
    return None, False


def summarize(path):
    recs = load_records(path)
    ans = [r for r in recs if r.get("answerable")]
    unans = [r for r in recs if not r.get("answerable")]
    changed, k4, k_stored, key_used = [], 0, 0, None
    for r in ans:
        v4 = r.get("status") == "answered" and bool(
            check_answer_correct(r.get("expected_answer"), r.get("parsed_answer") or ""))
        key_used, old = stored_value(r)
        k4 += v4
        k_stored += old
        if v4 != old:
            changed.append({"id": r.get("id"), "expected": r.get("expected_answer"),
                            "parsed": r.get("parsed_answer"), "stored": old, "v4": v4})
    abst = sum(r.get("status") == "abstained" for r in unans)
    return {"file": path.name, "stored_key": key_used, "n_answerable": len(ans),
            "correct_stored": k_stored, "correct_v4": k4,
            "n_unanswerable": len(unans), "abstained_unanswerable": abst,
            "changed": changed}


if __name__ == "__main__":
    out = [summarize(p) for p in sorted(RESULTS.glob("gen_*_rescored_v3.json"))]
    (RESULTS / "proxy_v4_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in out:
        print(f"{s['file']} (compared with key {s['stored_key']}): "
              f"v4 correct {s['correct_v4']}/{s['n_answerable']}, stored {s['correct_stored']}/{s['n_answerable']}; "
              f"unanswerable abstained {s['abstained_unanswerable']}/{s['n_unanswerable']}")
        for c in s["changed"]:
            print("  CHANGED", c)