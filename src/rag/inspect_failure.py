"""Show the gold chunk(s) and the top retrieved chunks for one question.
    python src/rag/inspect_failure.py cams_001 --method bm25
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.chunking import (chunk_texts, chunk_word_ranges, gold_chunks,  # noqa: E402
                          load_paper, locate_span)
from rag.eval_retrieval import make_retriever, strip_prefix  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("question_id")
ap.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25")
ap.add_argument("--chunk-size", type=int, default=120)
ap.add_argument("--overlap", type=int, default=20)
ap.add_argument("--top", type=int, default=3)
ap.add_argument("--strip-prefix", action="store_true")
ap.add_argument("--processed-dir", default="data/processed")
ap.add_argument("--questions", default="data/eval/questions.jsonl")
args = ap.parse_args()

questions = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
q = next((x for x in questions if x["id"] == args.question_id), None)
if q is None or not q["answerable"]:
    sys.exit("Question not found, or it is unanswerable (no gold chunk).")

paper = load_paper(Path(args.processed_dir) / f"{q['paper']}.txt")
ranges = chunk_word_ranges(len(paper.words), args.chunk_size, args.overlap)
texts = chunk_texts(paper, ranges)
gold = gold_chunks(ranges, locate_span(paper, q["evidence_span"], q["page"]))
query = strip_prefix(q["question"]) if args.strip_prefix else q["question"]
ranking = make_retriever(args.method, texts, q["paper"]).rank(query, max(args.top, 10))

print(f"QUESTION: {q['question']}\nEXPECTED: {q['expected_answer']}\nGOLD CHUNKS: {sorted(gold)}")
for g in sorted(gold):
    rank = ranking.index(g) + 1 if g in ranking else "not in top-10"
    print(f"\n--- GOLD chunk {g} (retrieved rank: {rank}) ---\n{texts[g]}")
for rank, c in enumerate(ranking[:args.top], 1):
    tag = " <- GOLD" if c in gold else ""
    print(f"\n--- RETRIEVED rank {rank}: chunk {c}{tag} ---\n{texts[c][:600]}")
