"""Add evaluation questions one by one, no JSON typing needed.
Run from repo root:  python legacy/add_question.py Attention
(the word is part of the paper's file name in data/processed)"""
import json
import re
import sys
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit("Usage: python legacy/add_question.py Attention")

part = sys.argv[1].lower()
files = [f for f in Path("data/processed").glob("*.txt") if part in f.stem.lower()]
if len(files) != 1:
    sys.exit(f"Expected exactly 1 paper matching '{part}', found {[f.name for f in files]}")
paper = files[0].stem
prefix = re.sub(r"[^a-z0-9]", "", paper.lower())[:4]

parts = re.split(r"<<PAGE (\d+)>>", files[0].read_text(encoding="utf-8"))
sentences = []  # (page, sentence)
for i in range(1, len(parts), 2):
    for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", parts[i + 1])):
        if len(s) > 20:
            sentences.append((int(parts[i]), s.strip()))

out = Path("data/eval/questions.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
existing = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
count = sum(1 for line in existing if line.strip() and json.loads(line)["paper"] == paper)
print(f"Paper: {paper} | questions so far for this paper: {count}")

while True:
    question = input("\nQuestion (just press Enter to stop): ").strip()
    if not question:
        break
    kind = input("Type: 1 = normal, 2 = table, 3 = unanswerable : ").strip()
    record = {"id": f"{prefix}_{count + 1:03d}", "paper": paper, "question": question}
    if kind == "3":
        record.update(type="unanswerable", answerable=False, expected_answer=None,
                      evidence_span=None, page=None)
    else:
        chosen = None
        while chosen is None:
            word = input("Search word to find the answer sentence: ").strip().lower()
            hits = [(p, s) for p, s in sentences if word and word in s.lower()][:10]
            if not hits:
                print("No match, try another word.")
                continue
            for n, (p, s) in enumerate(hits, 1):
                print(f"\n  {n}. [page {p}] {s}")
            pick = input("\nWhich number has the answer? (0 = search again): ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(hits):
                chosen = hits[int(pick) - 1]
        answer = input("Short correct answer (from that sentence): ").strip()
        record.update(type="table" if kind == "2" else "single_fact", answerable=True,
                      expected_answer=answer, evidence_span=chosen[1], page=chosen[0])
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    count += 1
    print(f"Saved {record['id']}.")