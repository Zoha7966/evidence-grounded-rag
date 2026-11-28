"""Sanity check retrieval logic against eval_retrieval.py baseline."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.chunking import load_paper, chunk_word_ranges, chunk_texts, locate_span, gold_chunks
from rag.eval_retrieval import make_retriever, strip_prefix

def run_retrieval_sanity_check(method: str = "bm25") -> dict[str, int]:
    """Retrieve top-5 for all answerable questions and return total and hits."""
    questions = [json.loads(l) for l in Path("data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_paper = {}
    for q in questions:
        by_paper.setdefault(q["paper"], []).append(q)

    hits = 0
    total = 0

    for paper_name, qs in by_paper.items():
        path = Path("data/processed") / f"{paper_name}.txt"
        paper = load_paper(path)
        ranges = chunk_word_ranges(len(paper.words), 120, 20)
        texts = chunk_texts(paper, ranges)
        retriever = make_retriever(method, texts, paper_name)

        for q in qs:
            if not q["answerable"]:
                continue
            located = locate_span(paper, q["evidence_span"], q["page"])
            gold = gold_chunks(ranges, located, 0.5)
            if not gold:
                continue

            query = strip_prefix(q["question"])
            ranking = retriever.rank(query, 5)

            hit = any(r in gold for r in ranking)
            if hit:
                hits += 1
            total += 1

    return {"hits": hits, "total": total}

if __name__ == "__main__":
    for m in ["bm25", "hybrid"]:
        res = run_retrieval_sanity_check(m)
        print(f"{m.upper()} Hit@5: {res['hits']}/{res['total']}")
        assert res["hits"] == 23 and res["total"] == 28, f"Sanity check failed for {m}: got {res['hits']}/{res['total']}"
    print("ALL RETRIEVAL SANITY CHECKS PASSED PERFECTLY!")
