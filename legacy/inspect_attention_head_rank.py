"""
Diagnose the exact stored Chroma chunks for the Transformer attention-head evidence.
Run from the same project directory that contains ./chroma_rag:
    python inspect_attention_head_rank.py

This reads the EXISTING collection. It does not read the PDF or re-chunk anything.
"""
import re
import sys
import chromadb

DB_PATH = "./chroma_rag"
COLLECTION_NAME = "attention_paper_small"
QUESTION = "How many attention heads does the Transformer use?"
PATTERN = re.compile(r"h\s*=\s*8", re.IGNORECASE)


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def chunk_index(chunk_id, metadata):
    if metadata and metadata.get("chunk_index") is not None:
        return metadata["chunk_index"]
    # Support collections whose IDs look like "chunk_0038" or "38".
    match = re.search(r"(\d+)$", str(chunk_id))
    return int(match.group(1)) if match else "unknown"


def main():
    try:
        client = chromadb.PersistentClient(path=DB_PATH)
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        print(f"Could not open {DB_PATH}/{COLLECTION_NAME}: {exc}")
        print("Run this from the same project folder as your RAG script.")
        sys.exit(1)

    total = collection.count()
    print(f"Database: {DB_PATH}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Stored chunks: {total}")
    if total == 0:
        print("Collection is empty.")
        sys.exit(1)

    # Step 1: inspect the exact texts already stored in Chroma.
    stored = collection.get(include=["documents", "metadatas"])
    matches = []
    for cid, doc, meta in zip(
        stored["ids"], stored["documents"], stored.get("metadatas") or [{}] * len(stored["ids"])
    ):
        normalized = normalize(doc)
        if PATTERN.search(normalized):
            matches.append({
                "id": str(cid),
                "index": chunk_index(cid, meta or {}),
                "text": normalized,
            })

    print("\nSTEP 1 — Exact stored-chunk scan (whitespace collapsed)")
    if not matches:
        print(r"No stored chunk matched h\s*=\s*8.")
        print("This can mean the expression is formatted differently in the stored text.")
    else:
        for item in matches:
            print(f"\nMATCH: id={item['id']}, chunk_index={item['index']}")
            print(item["text"])

    # Step 2: rank every stored chunk for the original query.
    # Chroma returns results ordered by increasing distance (closest first).
    result = collection.query(
        query_texts=[QUESTION],
        n_results=total,
        include=["documents", "metadatas", "distances"],
    )
    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result.get("metadatas", [[]])[0]
    distances = result["distances"][0]

    ranked_matches = []
    for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, distances), start=1):
        normalized = normalize(doc)
        if PATTERN.search(normalized):
            ranked_matches.append({
                "rank": rank,
                "id": str(cid),
                "index": chunk_index(cid, meta or {}),
                "distance": float(dist),
                "text": normalized,
            })

    print(f"\nSTEP 2 — Full ranking for query: {QUESTION!r}")
    print(f"Returned results: {len(ids)}")
    if not ranked_matches:
        print(r"No ranked result matched h\s*=\s*8.")
        print("Check Step 1: if a stored chunk matched there, inspect whether query() returned fewer results.")
        return

    for gold in ranked_matches:
        print(
            f"\nGOLD RESULT: rank={gold['rank']}/{len(ids)}, "
            f"id={gold['id']}, chunk_index={gold['index']}, "
            f"distance={gold['distance']:.6f}"
        )
        print("Gold chunk text:")
        print(gold["text"])

        first_non_gold = None
        for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, distances), start=1):
            if not PATTERN.search(normalize(doc)):
                first_non_gold = {
                    "rank": rank,
                    "id": str(cid),
                    "index": chunk_index(cid, meta or {}),
                    "distance": float(dist),
                }
                break

        if first_non_gold is None:
            print("No non-gold chunk exists in returned results.")
        else:
            # Since lower Chroma distance is better, positive gap means gold is farther/worse.
            signed_gap = gold["distance"] - first_non_gold["distance"]
            print(
                "First chunk WITHOUT the pattern: "
                f"rank={first_non_gold['rank']}, id={first_non_gold['id']}, "
                f"chunk_index={first_non_gold['index']}, "
                f"distance={first_non_gold['distance']:.6f}"
            )
            print(
                "Distance gap (gold - first non-gold) = "
                f"{signed_gap:+.6f} "
                "(positive means the gold chunk has a worse/larger distance; "
                "negative means the gold chunk is closer)."
            )


if __name__ == "__main__":
    main()
