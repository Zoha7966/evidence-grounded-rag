"""Usage (from repo root): python legacy/find_span.py Attention "attention heads"
Prints sentences containing the keyword, with page numbers, from data/processed."""
import re
import sys
from pathlib import Path

if len(sys.argv) < 3:
    sys.exit('Usage: python legacy\\find_span.py Attention "attention heads"')

name_part = sys.argv[1].lower()
keyword = " ".join(sys.argv[2:]).lower()

files = [f for f in Path("data/processed").glob("*.txt") if name_part in f.stem.lower()]
if len(files) != 1:
    sys.exit(f"Expected exactly 1 file matching '{name_part}', found {[f.name for f in files]}")

parts = re.split(r"<<PAGE (\d+)>>", files[0].read_text(encoding="utf-8"))
hits = 0
for i in range(1, len(parts), 2):
    page, body = parts[i], parts[i + 1]
    for sentence in re.split(r"(?<=[.!?])\s+", body):
        if keyword in sentence.lower():
            hits += 1
            print(f"\n[page {page}] {sentence.strip()}")
            if hits >= 10:
                sys.exit(0)
if hits == 0:
    print("No match.")