import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path


TYPES = {"single_fact", "table", "multi_chunk", "unanswerable"}
REQUIRED = {"id", "paper", "question", "type", "answerable",
            "expected_answer", "evidence_span", "page"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^a-z0-9]", "", s)


def load_pages(stem: str):
    path = Path("data/processed") / f"{stem}.txt"
    if not path.exists():
        return None
    parts = re.split(r"<<PAGE (\d+)>>", path.read_text(encoding="utf-8"))
    return {int(parts[i]): norm(parts[i + 1]) for i in range(1, len(parts), 2)}


# Updated: Accept file path as argument
file_path = Path("data/eval/questions.jsonl")
if len(sys.argv) > 1:
    file_path = Path(sys.argv[1])

errors, seen_ids, types, cache = [], set(), Counter(), {}
lines = file_path.read_text(encoding="utf-8").splitlines()
for n, line in enumerate(lines, 1):
    if not line.strip():
        continue
    try:
        q = json.loads(line)
    except json.JSONDecodeError as e:
        errors.append(f"line {n}: invalid JSON ({e})")
        continue
    tag = f"line {n} ({q.get('id', '?')})"
    missing = REQUIRED - q.keys()
    if missing:
        errors.append(f"{tag}: missing fields {sorted(missing)}")
        continue
    if q["id"] in seen_ids:
        errors.append(f"{tag}: duplicate id")
    seen_ids.add(q["id"])
    if q["type"] not in TYPES:
        errors.append(f"{tag}: type must be one of {sorted(TYPES)}")
    types[q["type"]] += 1
    if q["answerable"] != (q["type"] != "unanswerable"):
        errors.append(f"{tag}: 'answerable' does not match 'type'")
    if q["answerable"]:
        if not q["expected_answer"] or not q["evidence_span"]:
            errors.append(f"{tag}: answerable question needs expected_answer and evidence_span")
            continue
        if q["paper"] not in cache:
            cache[q["paper"]] = load_pages(q["paper"])
        pages = cache[q["paper"]]
        if pages is None:
            errors.append(f"{tag}: no data/processed/{q['paper']}.txt")
            continue
        span = norm(q["evidence_span"])
        found = [p for p, body in pages.items() if span in body]
        if not found:
            errors.append(f"{tag}: evidence_span not found verbatim in {q['paper']} "
                          "(copy it exactly from one page)")
        elif q["page"] not in found:
            errors.append(f"{tag}: span is on page(s) {found}, but 'page' says {q['page']}")
    else:
        if q["expected_answer"] is not None or q["evidence_span"] is not None:
            errors.append(f"{tag}: unanswerable question must have null answer and span")

print("Counts by type:", dict(types), "| total:", sum(types.values()))
if errors:
    print(f"\n{len(errors)} problem(s):")
    for e in errors:
        print(" -", e)
    sys.exit(1)
print("All questions valid.")
