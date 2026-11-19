import re
import chromadb

DB_PATH = "./chroma_rag"
COLLECTION_NAME = "attention_paper_small"


EVALS = [
    {
        "name": "Attention heads",
        "question": "How many attention heads does the base Transformer use?",
        "gold": "h = 8",
        "pattern": re.compile(r"h\s*=\s*8", re.I),
    },
    {
        "name": "Adam beta2",
        "question": "What beta2 value was used with the Adam optimizer?",
        "gold": "0.98",
        "pattern": re.compile(
            r"β\s*2\s*=\s*0\.98|beta\s*2\s*=\s*0\.98",
            re.I,
        ),
    },
    {
        "name": "Training steps",
        "question": "How many training steps were used to train the Transformer?",
        "gold": "100,000",
        "pattern": re.compile(r"100\s*,\s*000"),
    },
    {
        "name": "Encoder layers",
        "question": "How many layers are there in the Transformer encoder?",
        "gold": "N = 6",
        "pattern": re.compile(r"N\s*=\s*6"),
    },
    {
        "name": "Model dimension",
        "question": "What is the model dimension d_model in the base Transformer?",
        "gold": "512",
        "pattern": re.compile(r"d[_\s]*model\s*=?\s*512|d_model\s*=\s*512", re.I),
    },
    {
        "name": "Feed-forward inner dimension",
        "question": "What is the inner dimension of the feed-forward network?",
        "gold": "2048",
        "pattern": re.compile(r"2048"),
    },
    {
        "name": "English-German BLEU",
        "question": "What BLEU score did the base Transformer achieve on the English-to-German translation task?",
        "gold": "28.4",
        "pattern": re.compile(r"28\.4"),
    },
    {
        "name": "Beam size",
        "question": "What beam size was used during decoding?",
        "gold": "beam size of 4",
        "pattern": re.compile(r"beam\s+size\s+of\s+4", re.I),
    },
]



def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def main():
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    total = collection.count()

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Stored chunks: {total}")

    stored = collection.get(include=["documents", "metadatas"])
    stored_docs = [
        (cid, normalize(doc), meta or {})
        for cid, doc, meta in zip(
            stored["ids"], stored["documents"], stored["metadatas"]
        )
    ]

    results = []  # (name, status, rank)

    for item in EVALS:
        print(f"\n{'=' * 55}")
        print(item["name"], "| Gold:", item["gold"])

        hits = [
            (cid, meta)
            for cid, doc, meta in stored_docs
            if item["pattern"].search(doc)
        ]

        # Gold pattern database mein hi nahi mila: ye retrieval ki galti nahi,
        # pattern ki galti hai. Is sawal ko score mein mat ginो.
        if not hits:
            print("INVALID: gold pattern not found in stored documents. Skipping.")
            results.append((item["name"], "invalid", None))
            continue

        for cid, meta in hits:
            print("Stored gold chunk:", cid, "| chunk_index:", meta.get("chunk_index"))

        result = collection.query(
            query_texts=[item["question"]],
            n_results=total,
            include=["documents", "distances"],
        )

        found_rank = None
        for rank, (cid, doc, distance) in enumerate(
            zip(result["ids"][0], result["documents"][0], result["distances"][0]),
            start=1,
        ):
            if item["pattern"].search(normalize(doc)):
                found_rank = rank
                print(
                    f"Gold rank: {rank}/{total} | chunk={cid} | distance={distance:.6f}"
                )
                break

        results.append((item["name"], "valid", found_rank))

    valid = [r for r in results if r[1] == "valid"]
    n = len(valid)
    recall5 = sum(r[2] is not None and r[2] <= 5 for r in valid)
    recall10 = sum(r[2] is not None and r[2] <= 10 for r in valid)

    print(f"\n{'=' * 55}")
    print(f"Valid questions: {n}/{len(EVALS)}")
    if n:
        print(f"Recall@5  = {recall5}/{n} = {recall5 / n:.3f}")
        print(f"Recall@10 = {recall10}/{n} = {recall10 / n:.3f}")

    for name, status, rank in results:
        print(f"{name}: status={status}, rank={rank}")


if __name__ == "__main__":
    main()