from pypdf import PdfReader


# ==========================================
# 1. EXTRACT FULL PDF TEXT
# ==========================================

pdf_path = "Attention_is_all_you_need"

reader = PdfReader(pdf_path)

full_text = ""

for page in reader.pages:
    text = page.extract_text() or ""
    full_text += text + "\n"


print("=" * 30)
print("FULL DOCUMENT")
print("=" * 30)

print("Total pages:", len(reader.pages))
print("Total characters:", len(full_text))


# ==========================================
# 2. CHUNKING FUNCTION
# ==========================================

def chunk_text(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50
) -> list[str]:

    """
    Split text into overlapping chunks.

    chunk_size = number of words in each chunk
    overlap    = number of words shared between chunks
    """

    words = text.split()

    chunks = []

    # Example:
    # chunk_size = 300
    # overlap = 50
    # step = 250
    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunk = " ".join(chunk_words)

        chunks.append(chunk)

        # Stop once we have reached the end
        if start + chunk_size >= len(words):
            break

    return chunks


# ==========================================
# 3. CREATE CHUNKS
# ==========================================

chunks = chunk_text(
    full_text,
    chunk_size=300,
    overlap=50
)


# ==========================================
# 4. CHUNKING RESULTS
# ==========================================

print("\n" + "=" * 30)
print("CHUNKING")
print("=" * 30)

print("Total words:", len(full_text.split()))
print("Total chunks:", len(chunks))


# ==========================================
# 5. VERIFY OVERLAP
# ==========================================

print("\n" + "=" * 30)
print("OVERLAP CHECK")
print("=" * 30)
print("\nActual overlap:")
print(chunks[0].split()[-50:] == chunks[1].split()[:50])

print("\nLast 50 words of Chunk 0:")
print(chunks[0].split()[-50:])

print("\nFirst 50 words of Chunk 1:")
print(chunks[1].split()[:50])
print("\nLast 15 words of Chunk 0:")
print(chunks[0].split()[-15:])

print("\nFirst 15 words of Chunk 1:")
print(chunks[1].split()[:15])


# ==========================================
# 6. INSPECT A MIDDLE CHUNK
# ==========================================

print("\n" + "=" * 30)
print("MIDDLE CHUNK")
print("=" * 30)

middle_index = len(chunks) // 2

print("Middle chunk index:", middle_index)
print("\n")
print(chunks[middle_index])

 
import chromadb

client = chromadb.PersistentClient(path="./chroma_rag")
collection = client.get_or_create_collection(name="attention_paper")

collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    metadatas=[{"chunk_index": i} for i in range(len(chunks))]
)


import chromadb

# Step 1: Persistent ChromaDB client
client = chromadb.PersistentClient(path="./chroma_rag")

# Step 2: Create/get a separate collection for paper chunks
collection = client.get_or_create_collection(
    name="attention_paper"
)

# Step 3: Store chunks only if collection is empty
# This prevents duplicate-ID errors when you rerun the script.
if collection.count() == 0:
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=chunks,
        metadatas=[
            {"chunk_index": i}
            for i in range(len(chunks))
        ]
    )
    print(f"Stored {len(chunks)} chunks.")
else:
    print(f"Collection already contains {collection.count()} chunks.")

# Step 4: Ask a real question from the paper
question = "How many parameters does GPT-4 have?"

results = collection.query(
    query_texts=[question],
    n_results=3
)

# Step 5: Display the top 3 retrieved chunks
print("\nQuestion:", question)
print("\nTop 3 retrieved chunks:")

for rank, (chunk_id, document, distance) in enumerate(
    zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0]
    ),
    start=1
):
    print(f"\n--- Result {rank} ---")
    print("Chunk ID:", chunk_id)
    print("Distance:", round(distance, 4))
    print("Contains 'BLEU':", "BLEU" in document)
    print("Text:", document[:700])

# Step 6: Check whether the expected information was retrieved
found = any(
    "GPT-4" in document
    for document in results["documents"][0]
)

print("\nExpected information in top 3:", found)
 
import chromadb

# 1. Create smaller chunks
small_chunks = chunk_text(
    full_text,
    chunk_size=120,
    overlap=20
)

print("Small chunk count:", len(small_chunks))

# 2. Create a NEW collection
client = chromadb.PersistentClient(path="./chroma_rag")

small_collection = client.get_or_create_collection(
    name="attention_paper_small"
)

# 3. Store chunks only once
if small_collection.count() == 0:
    small_collection.add(
        ids=[str(i) for i in range(len(small_chunks))],
        documents=small_chunks,
        metadatas=[
            {"chunk_index": i}
            for i in range(len(small_chunks))
        ]
    )

print("Stored chunks:", small_collection.count())

# 4. Ask the optimizer question
question = "What optimizer did they use and what were its hyperparameters?"

# Retrieve all chunks so we can locate the Adam chunk
results = small_collection.query(
    query_texts=[question],
    n_results=small_collection.count()
)

ranked_ids = results["ids"][0]
ranked_docs = results["documents"][0]
ranked_distances = results["distances"][0]

# 5. Print Top 3 results
print("\nTOP 3 RESULTS")

for i in range(min(3, len(ranked_ids))):
    print(f"\nRank: {i + 1}")
    print("Chunk ID:", ranked_ids[i])
    print("Distance:", round(ranked_distances[i], 4))
    print("Adam present:", "Adam" in ranked_docs[i])
    print("0.98 present:", "0.98" in ranked_docs[i])
    print("Text:", ranked_docs[i][:500])

# 6. Find the chunks containing Adam and 0.98
adam_matches = [
    (int(chunk_id), ranked_distances[i], i + 1)
    for i, (chunk_id, doc) in enumerate(
        zip(ranked_ids, ranked_docs)
    )
    if "Adam" in doc
]

beta_matches = [
    int(chunk_id)
    for chunk_id, doc in zip(ranked_ids, ranked_docs)
    if "0.98" in doc
]

print("\nADAM CHUNKS (ID, distance, retrieval rank):")
print([
    (cid, round(float(dist), 4), rank)
    for cid, dist, rank in adam_matches
])

print("\nCHUNKS CONTAINING 0.98:")
print(beta_matches)

# 7. Compare Adam chunk with retrieval rank 2
if adam_matches and len(ranked_distances) >= 2:
    adam_id, adam_distance, adam_rank = adam_matches[0]

    print("\nAdam chunk ID:", adam_id)
    print("Adam chunk distance:", round(float(adam_distance), 4))
    print("Adam chunk rank:", adam_rank)

    if adam_rank == 1:
        margin = ranked_distances[1] - adam_distance
        print("Margin over rank 2:", round(float(margin), 4))
    else:
        print("Adam is not rank 1; no positive rank-1 margin to report.")

    print(
        "Adam and 0.98 in same chunk:",
        any(adam_id == beta_id for beta_id in beta_matches)
    )
