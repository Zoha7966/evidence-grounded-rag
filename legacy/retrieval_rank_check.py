"""
Retrieval-rank diagnostic for the existing Attention Is All You Need RAG project.

Run this from the same project folder as g_in_rag_.py:
    python retrieval_rank_check.py

This script does NOT modify your Chroma collection or your main RAG code.
It uses the existing ./chroma_rag collection: attention_paper_small.
"""

import re
import sys
import chromadb

DB_PATH = "./chroma_rag"
COLLECTION_NAME = "attention_paper_small"
TOP_K = 5

QUESTIONS = [
    {
        "label": "Q1 - Transformer attention heads",
        "question": "How many attention heads does the Transformer use?",
        "gold": "h = 8",
        "answerable": True,
        "gold_patterns": [r"\bh\s*=\s*8\b", r"\b8\s+heads?\b"],
    },
    {
        "label": "Q2 - Adam optimizer",
        "question": "Which optimizer was used, and what hyperparameters were used?",
        "gold": "0.98",
        "answerable": True,
        "gold_patterns": [r"\b0\s*\.\s*98\b"],
    },
    {
        "label": "Q3 - GPT-4 parameter count",
        "question": "How many parameters does GPT-4 have?",
        "gold": None,
        "answerable": False,
        "gold_patterns": [],
    },
    {
        "label": "Q4 - BERT layer count",
        "question": "How many layers does BERT have?",
        "gold": None,
        "answerable": False,
        "gold_patterns": [],
    },
]


def has_gold_evidence(document, patterns):
    """Return True if a retrieved chunk contains one of the gold patterns."""
    text = document.lower()
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def main():
    try:
        client = chromadb.PersistentClient(path=DB_PATH)
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        print("ERROR: Could not open the existing Chroma collection.")
        print(f"Expected database path: {DB_PATH}")
        print(f"Expected collection: {COLLECTION_NAME}")
        print(f"Details: {exc}")
        print("\nRun this script from the same project folder where g_in_rag_.py runs.")
        sys.exit(1)

    total = collection.count()
    print("=" * 78)
    print("RETRIEVAL-RANK DIAGNOSTIC")
    print("=" * 78)
    print(f"Database: {DB_PATH}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Stored chunks: {total}")
    print(f"Top-K: {min(TOP_K, total)}")
    print("Gold-rank definition: first retrieved chunk containing the gold evidence.")
    print("For gold=None, the expected result is no gold evidence in this paper.")
    print()

    if total == 0:
        print("ERROR: Collection is empty. Run your main script first to build it.")
        sys.exit(1)

    for item in QUESTIONS:
        print("-" * 78)
        print(item["label"])
        print("Question:", item["question"])
        print("Gold:", repr(item["gold"]))

        result = collection.query(
            query_texts=[item["question"]],
            n_results=min(TOP_K, total),
            include=["documents", "metadatas", "distances"],
        )

        docs = result["documents"][0]
        ids = result["ids"][0]
        distances = result["distances"][0]
        metadatas = result.get("metadatas", [[]])[0]

        found_rank = None
        for rank, document in enumerate(docs, start=1):
            if item["answerable"] and has_gold_evidence(document, item["gold_patterns"]):
                found_rank = rank
                break

        if item["answerable"]:
            print("Gold evidence rank:", found_rank)
            if found_rank is None:
                print("INTERPRETATION: gold evidence was NOT found in the retrieved top-K chunks.")
                print("This suggests a retrieval/ranking issue OR a gold-pattern formatting mismatch.")
            else:
                print("INTERPRETATION: gold evidence was found in the retrieved results.")
                print("If the model still answers incorrectly, generation/evidence-use may be the issue.")
        else:
            print("Gold evidence rank: None (expected; question is unanswerable from this paper)")
            print("Note: this alone does not prove retrieval quality; the source paper should not provide the requested fact.")

        print("\nRetrieved chunks:")
        for rank, (chunk_id, document, distance) in enumerate(zip(ids, docs, distances), start=1):
            metadata = metadatas[rank - 1] if rank - 1 < len(metadatas) else {}
            marked = (
                "  <== GOLD EVIDENCE"
                if item["answerable"] and has_gold_evidence(document, item["gold_patterns"])
                else ""
            )
            print(f"\n  Rank {rank} | chunk_id={chunk_id} | distance={distance:.4f} | metadata={metadata}{marked}")
            print("  " + document.replace("\n", " ")[:900])
            if len(document) > 900:
                print("  ... [chunk truncated for display]")

        if not item["answerable"]:
            mentions = []
            for rank, (chunk_id, document) in enumerate(zip(ids, docs), start=1):
                if re.search(r"\b(gpt[\s-]?4|bert)\b", document, flags=re.IGNORECASE):
                    mentions.append((rank, chunk_id))
            print("\nEntity mentions in top-K (context only, not gold evidence):", mentions or "none")

        print()

    print("=" * 78)
    print("DONE — paste the complete terminal output back into ChatGPT.")
    print("=" * 78)


if __name__ == "__main__":
    main()
