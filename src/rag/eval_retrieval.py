"""Retrieval baseline evaluation (retrieval only, no LLM).

Run from the repo root, for example:
    python src/rag/eval_retrieval.py --method bm25  --name bm25_c120_o20
    python src/rag/eval_retrieval.py --method dense --name dense_c120_o20
    python src/rag/eval_retrieval.py --method hybrid --name hybrid_c120_o20
Each paper is indexed separately; its answerable questions are searched only in it.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.chunking import (chunk_texts, chunk_word_ranges, gold_chunks,  # noqa: E402
                          load_paper, locate_span)
from rag.metrics import hit_at_k, precision_at_k, recall_at_k, reciprocal_rank  # noqa: E402

KS = (1, 3, 5, 10)
_counter = itertools.count()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def strip_prefix(question: str) -> str:
    """Remove a leading 'In the <paper name>, ' (added to questions to name the paper)."""
    return re.sub(r"^In the [^,]+, ", "", question)


class BM25Retriever:
    def __init__(self, chunks: list[str]):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(c) for c in chunks])

    def rank(self, question: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))  # ties: lower index
        return order[:k]


class DenseRetriever:
    def __init__(self, chunks: list[str], paper_name: str, embedding_function=None):
        import chromadb
        from chromadb.utils import embedding_functions
        ef = embedding_function or embedding_functions.DefaultEmbeddingFunction()
        name = f"p{next(_counter)}_" + re.sub(r"[^A-Za-z0-9]", "_", paper_name)
        self.col = chromadb.EphemeralClient().create_collection(
            name=name, metadata={"hnsw:space": "cosine"}, embedding_function=ef)
        for start in range(0, len(chunks), 100):
            batch = chunks[start:start + 100]
            self.col.add(ids=[str(i) for i in range(start, start + len(batch))], documents=batch)
        self.n = len(chunks)

    def rank(self, question: str, k: int) -> list[int]:
        res = self.col.query(query_texts=[question], n_results=min(k, self.n))
        return [int(i) for i in res["ids"][0]]


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank). k=60 is the usual default."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


class HybridRetriever:
    """BM25 + dense, merged with Reciprocal Rank Fusion."""

    def __init__(self, chunks: list[str], paper_name: str, embedding_function=None, depth: int = 50):
        self.bm25 = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, paper_name, embedding_function)
        self.depth = depth

    def rank(self, question: str, k: int) -> list[int]:
        fused = rrf_fuse([self.bm25.rank(question, self.depth),
                          self.dense.rank(question, self.depth)])
        return fused[:k]


def make_retriever(method: str, texts: list[str], paper_name: str):
    if method == "bm25":
        return BM25Retriever(texts)
    if method == "dense":
        return DenseRetriever(texts, paper_name)
    return HybridRetriever(texts, paper_name)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out = {"n": n, "MRR": sum(r["rr"] for r in rows) / n}
    for k in KS:
        out[f"hit@{k}"] = sum(r[f"hit@{k}"] for r in rows) / n
        out[f"recall@{k}"] = sum(r[f"recall@{k}"] for r in rows) / n
        out[f"precision@{k}"] = sum(r[f"precision@{k}"] for r in rows) / n
    return out


def print_table(summaries: dict[str, dict]) -> None:
    header = ["group", "n", "hit@1", "hit@3", "hit@5", "hit@10", "rec@5", "MRR"]
    print("\n" + " | ".join(f"{h:>14}" if i == 0 else f"{h:>7}" for i, h in enumerate(header)))
    for name, s in summaries.items():
        if s["n"] == 0:
            continue
        vals = [s["n"], s["hit@1"], s["hit@3"], s["hit@5"], s["hit@10"], s["recall@5"], s["MRR"]]
        cells = [f"{vals[0]:>7d}"] + [f"{v:>7.3f}" for v in vals[1:]]
        print(f"{name[:14]:>14} | " + " | ".join(cells))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["bm25", "dense", "hybrid"], required=True)
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--min-coverage", type=float, default=0.5)
    ap.add_argument("--strip-prefix", action="store_true",
                    help="search with the question minus its leading 'In the <paper>, '")
    ap.add_argument("--name", default=None)
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--questions", default="data/eval/questions.jsonl")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args(argv)
    name = args.name or f"{args.method}_c{args.chunk_size}_o{args.overlap}"

    questions = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_paper: dict[str, list[dict]] = {}
    for q in questions:
        by_paper.setdefault(q["paper"], []).append(q)

    rows: list[dict] = []
    skipped: list[str] = []
    n_chunks: dict[str, int] = {}
    t0 = time.time()
    for paper_name, qs in by_paper.items():
        path = Path(args.processed_dir) / f"{paper_name}.txt"
        if not path.exists():
            skipped += [f"{q['id']}: missing {path}" for q in qs]
            continue
        paper = load_paper(path)
        ranges = chunk_word_ranges(len(paper.words), args.chunk_size, args.overlap)
        texts = chunk_texts(paper, ranges)
        n_chunks[paper_name] = len(texts)
        retriever = make_retriever(args.method, texts, paper_name)
        for q in qs:
            if not q["answerable"]:
                continue
            located = locate_span(paper, q["evidence_span"], q["page"])
            gold = gold_chunks(ranges, located, args.min_coverage)
            if not gold:
                skipped.append(f"{q['id']}: evidence span not found")
                continue
            query = strip_prefix(q["question"]) if args.strip_prefix else q["question"]
            ranking = retriever.rank(query, max(KS))
            row = {"id": q["id"], "paper": paper_name, "type": q["type"],
                   "gold": sorted(gold), "retrieved": ranking,
                   "first_gold_rank": next((r for r, c in enumerate(ranking, 1) if c in gold), None),
                   "rr": reciprocal_rank(ranking, gold)}
            for k in KS:
                row[f"hit@{k}"] = hit_at_k(ranking, gold, k)
                row[f"recall@{k}"] = recall_at_k(ranking, gold, k)
                row[f"precision@{k}"] = precision_at_k(ranking, gold, k)
            rows.append(row)

    summaries = {"ALL": summarize(rows)}
    for p in by_paper:
        summaries[p] = summarize([r for r in rows if r["paper"] == p])
    print(f"run: {name} | method={args.method} chunk={args.chunk_size} overlap={args.overlap} "
          f"min_coverage={args.min_coverage} strip_prefix={args.strip_prefix} | chunks per paper: {n_chunks}")
    print_table(summaries)
    if skipped:
        print("\nSKIPPED:", *skipped, sep="\n  ")
    misses = [r for r in rows if r["first_gold_rank"] is None or r["first_gold_rank"] > 5]
    if misses:
        print("\nGold chunk NOT in top-5 (for error analysis):")
        for r in misses:
            print(f"  {r['id']}: first gold rank = {r['first_gold_rank']}, gold = {r['gold']}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    result = {"name": name, "config": vars(args), "chunks_per_paper": n_chunks,
              "seconds": round(time.time() - t0, 2), "summary": summaries,
              "skipped": skipped, "per_question": rows}
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved results/{name}.json")


if __name__ == "__main__":
    main()
