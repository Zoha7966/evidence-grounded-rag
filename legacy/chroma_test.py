import time
import numpy as np
import chromadb
import pandas as pd

# Load embeddings
embeddings = np.load("article_embeddings.npy").astype("float32")

# Load metadata
metadata = pd.read_csv("article_metadata.csv")

titles = metadata["Title"].tolist()

print("Embeddings shape:", embeddings.shape)
print("Number of titles:", len(titles))


# Create persistent Chroma database
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="news_articles"
)

print("Collection ready.")
print("Existing items:", collection.count())


# Add data only if collection is empty
if collection.count() == 0:

    start = time.perf_counter()

    collection.add(
        ids=[str(i) for i in range(len(embeddings))],
        embeddings=embeddings.tolist(),
        documents=titles,
        metadatas=[
            {"index": i}
            for i in range(len(embeddings))
        ]
    )

    add_time = time.perf_counter() - start

    print(f"Add time: {add_time:.6f} seconds")

else:
    print("Data already exists. Skipping add().")


# Query
start = time.perf_counter()

results = collection.query(
    query_embeddings=[embeddings[0].tolist()],
    n_results=10
)

query_time = time.perf_counter() - start

print(f"Query time: {query_time:.6f} seconds")


# Get distances
distances = results["distances"][0]

# Convert Chroma L2² distance to cosine similarity
# Because embeddings are normalized:
# cosine_similarity = 1 - (distance / 2)

similarities = [
    1 - (distance / 2)
    for distance in distances
]


print("\nIDs:")
print(results["ids"][0])


print("\nDistances:")
print(distances)


print("\nCosine Similarities:")
for rank, similarity in enumerate(similarities, start=1):
    print(f"{rank}. {similarity:.7f}")


print("\nDocuments:")
for rank, title in enumerate(results["documents"][0], start=1):
    print(f"{rank}. {title}")