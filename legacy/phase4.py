# # # import os
# # # import numpy as np
# # # import pandas as pd

# # # from sentence_transformers import SentenceTransformer


# # # # --------------------------------------------------
# # # # 1. Configuration
# # # # --------------------------------------------------

# # # CSV_PATH = "unlabeled_data.csv"

# # # TEXT_COLUMN = "Title"

# # # EMBEDDINGS_PATH = "article_embeddings.npy"
# # # METADATA_PATH = "article_metadata.csv"

# # # MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# # # # --------------------------------------------------
# # # # 2. Load dataset
# # # # --------------------------------------------------

# # # df = pd.read_csv(CSV_PATH)

# # # print("Dataset shape:", df.shape)
# # # print("Columns:", df.columns.tolist())


# # # # --------------------------------------------------
# # # # 3. Clean text
# # # # --------------------------------------------------

# # # df[TEXT_COLUMN] = (
# # #     df[TEXT_COLUMN]
# # #     .fillna("")
# # #     .astype(str)
# # #     .str.strip()
# # # )

# # # # Remove empty rows
# # # df = df[df[TEXT_COLUMN] != ""].reset_index(drop=True)

# # # texts = df[TEXT_COLUMN].tolist()

# # # print("Texts available:", len(texts))


# # # # --------------------------------------------------
# # # # 4. Load SBERT model
# # # # --------------------------------------------------

# # # model = SentenceTransformer(MODEL_NAME)

# # # print("Model loaded:", MODEL_NAME)


# # # # --------------------------------------------------
# # # # 5. Generate embeddings
# # # # --------------------------------------------------

# # # embeddings = model.encode(
# # #     texts,
# # #     batch_size=32,
# # #     show_progress_bar=True,
# # #     convert_to_numpy=True,
# # #     normalize_embeddings=True
# # # )


# # # # --------------------------------------------------
# # # # 6. Check embedding shape
# # # # --------------------------------------------------

# # # print("Embeddings shape:", embeddings.shape)

# # # print("Number of articles:", embeddings.shape[0])
# # # print("Embedding dimension:", embeddings.shape[1])


# # # # --------------------------------------------------
# # # # 7. Save embeddings
# # # # --------------------------------------------------

# # # np.save(EMBEDDINGS_PATH, embeddings)

# # # df.to_csv(METADATA_PATH, index=False)

# # # print(f"Embeddings saved to: {EMBEDDINGS_PATH}")
# # # print(f"Metadata saved to: {METADATA_PATH}")
# # import numpy as np
# # import time


# # def cosine_sim_bruteforce(query_vec, all_vecs):
# #     query_norm = query_vec / np.linalg.norm(query_vec)

# #     all_norm = (
# #         all_vecs
# #         / np.linalg.norm(all_vecs, axis=1, keepdims=True)
# #     )

# #     return all_norm @ query_norm


# # # Load saved embeddings
# # embeddings = np.load("article_embeddings.npy")

# # print("Embeddings shape:", embeddings.shape)


# # # Select first article as query
# # query_vector = embeddings[0]


# # # Measure search time
# # start = time.perf_counter()

# # scores = cosine_sim_bruteforce(
# #     query_vector,
# #     embeddings
# # )

# # top10 = np.argsort(scores)[-10:][::-1]

# # elapsed_time = time.perf_counter() - start


# # print(
# #     f"Brute-force search took {elapsed_time:.6f} seconds "
# #     f"for {len(embeddings)} articles"
# # )

# # print("\nTop 10 article indices:")
# # print(top10)

# # print("\nTop 10 similarity scores:")
# # print(scores[top10])
# import numpy as np
# import pandas as pd
# import time


# # ==========================================================
# # 1. Configuration
# # ==========================================================

# EMBEDDINGS_PATH = "article_embeddings.npy"
# METADATA_PATH = "article_metadata.csv"

# TEXT_COLUMN = "Title"


# # ==========================================================
# # 2. Load embeddings and metadata
# # ==========================================================

# embeddings = np.load(EMBEDDINGS_PATH)
# metadata = pd.read_csv(METADATA_PATH)

# print("Original embeddings shape:", embeddings.shape)
# print("Metadata shape:", metadata.shape)

# assert len(embeddings) == len(metadata), (
#     "Number of embeddings and metadata rows do not match."
# )


# # ==========================================================
# # 3. Brute-force cosine similarity
# # ==========================================================

# def cosine_sim_bruteforce(query_vec, all_vecs):
#     query_norm = query_vec / np.linalg.norm(query_vec)

#     all_norm = (
#         all_vecs
#         / np.linalg.norm(all_vecs, axis=1, keepdims=True)
#     )

#     return all_norm @ query_norm


# # ==========================================================
# # 4. Part 1 — Query article and top-4 matches
# # ==========================================================

# query_index = 0
# query_vector = embeddings[query_index]

# start = time.perf_counter()

# scores = cosine_sim_bruteforce(
#     query_vector,
#     embeddings
# )

# elapsed_time = time.perf_counter() - start

# # Top 5 includes the query article itself.
# top5 = np.argsort(scores)[-5:][::-1]

# print("\n" + "=" * 70)
# print("PART 1 — QUERY ARTICLE AND TOP-4 MATCHES")
# print("=" * 70)

# print(f"\nQuery article index: {query_index}")
# print(f"Query article title: {metadata.iloc[query_index][TEXT_COLUMN]}")
# print(f"Query article score: {scores[query_index]:.6f}")

# print("\nTop 4 matches excluding the query article:\n")

# # Exclude the query article itself.
# top4_matches = [
#     index for index in top5
#     if index != query_index
# ][:4]

# for rank, index in enumerate(top4_matches, start=1):
#     title = metadata.iloc[index][TEXT_COLUMN]
#     score = scores[index]

#     print(f"{rank}. Article index: {index}")
#     print(f"   Similarity score: {score:.6f}")
#     print(f"   Title: {title}")
#     print()


# # ==========================================================
# # 5. Part 2 — Investigate duplicate-score cluster
# # ==========================================================

# print("\n" + "=" * 70)
# print("PART 2 — DUPLICATE-SCORE CLUSTER INVESTIGATION")
# print("=" * 70)

# # Find the top 10 results again.
# top10 = np.argsort(scores)[-10:][::-1]

# print("\nTop 10 results:\n")

# for rank, index in enumerate(top10, start=1):
#     title = metadata.iloc[index][TEXT_COLUMN]
#     score = scores[index]

#     print(
#         f"{rank}. Index: {index} | "
#         f"Score: {score:.8f} | "
#         f"Title: {title}"
#     )


# # Identify repeated score values in the top 10.
# score_counts = {}

# for index in top10:
#     rounded_score = round(float(scores[index]), 8)

#     if rounded_score not in score_counts:
#         score_counts[rounded_score] = []

#     score_counts[rounded_score].append(index)


# print("\nRepeated-score groups:\n")

# for score_value, indices in score_counts.items():

#     if len(indices) > 1:
#         print(f"Score: {score_value}")
#         print(f"Indices: {indices}")

#         for index in indices:
#             title = metadata.iloc[index][TEXT_COLUMN]
#             print(f"  - Index {index}: {title}")

#         print()


# # ==========================================================
# # 6. Check exact duplicate text
# # ==========================================================

# print("\n" + "-" * 70)
# print("EXACT TEXT DUPLICATE CHECK")
# print("-" * 70)

# top10_texts = metadata.iloc[top10][TEXT_COLUMN].fillna("").astype(str)

# duplicate_texts = top10_texts[
#     top10_texts.duplicated(keep=False)
# ]

# if duplicate_texts.empty:
#     print("No exact duplicate titles found in the top 10.")
# else:
#     print("Exact duplicate titles found:")
#     print(duplicate_texts.to_string())


# # ==========================================================
# # 7. Part 3 — Scale to 500,000 rows
# # ==========================================================

# print("\n" + "=" * 70)
# print("PART 3 — ARTIFICIAL SCALING TEST")
# print("=" * 70)

# big_embeddings = np.tile(
#     embeddings,
#     (100, 1)
# )

# print("Big embeddings shape:", big_embeddings.shape)

# # Use the first vector as the query.
# big_query_vector = big_embeddings[0]

# start = time.perf_counter()

# big_scores = cosine_sim_bruteforce(
#     big_query_vector,
#     big_embeddings
# )

# big_elapsed_time = time.perf_counter() - start

# big_top10 = np.argsort(big_scores)[-10:][::-1]

# print(
#     f"\nBrute-force search took "
#     f"{big_elapsed_time:.6f} seconds "
#     f"for {len(big_embeddings)} articles."
# )

# print("\nTop 10 indices from big corpus:")
# print(big_top10)

# print("\nTop 10 scores from big corpus:")
# print(big_scores[big_top10])


# # ==========================================================
# # 8. Timing comparison
# # ==========================================================

# print("\n" + "=" * 70)
# print("TIMING COMPARISON")
# print("=" * 70)

# print(f"Original corpus size: {len(embeddings):,}")
# print(f"Original search time: {elapsed_time:.6f} seconds")

# print(f"\nScaled corpus size: {len(big_embeddings):,}")
# print(f"Scaled search time: {big_elapsed_time:.6f} seconds")

# if elapsed_time > 0:
#     slowdown = big_elapsed_time / elapsed_time

#     print(f"\nApproximate slowdown: {slowdown:.2f}x")
# import time
# import numpy as np
# import pandas as pd
# import faiss


# # ==========================================================
# # 1. Configuration
# # ==========================================================

# EMBEDDINGS_PATH = "article_embeddings.npy"
# METADATA_PATH = "article_metadata.csv"

# TEXT_COLUMN = "Title"
# TOP_K = 10


# # ==========================================================
# # 2. Load data
# # ==========================================================

# embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
# metadata = pd.read_csv(METADATA_PATH)

# print("Embeddings shape:", embeddings.shape)
# print("Metadata shape:", metadata.shape)

# assert len(embeddings) == len(metadata)


# # ==========================================================
# # 3. Select query
# # ==========================================================

# query_index = 0

# query_vector = embeddings[query_index:query_index + 1]

# print("\nQuery article:")
# print(metadata.iloc[query_index][TEXT_COLUMN])


# # ==========================================================
# # 4. Build FAISS exact index
# # ==========================================================

# dimension = embeddings.shape[1]

# index = faiss.IndexFlatIP(dimension)

# print("\nFAISS index created.")
# print("Index dimension:", dimension)
# print("Index type: IndexFlatIP")


# # ==========================================================
# # 5. Add embeddings to index
# # ==========================================================

# start = time.perf_counter()

# index.add(embeddings)

# index_build_time = time.perf_counter() - start

# print(f"Index build time: {index_build_time:.6f} seconds")
# print("Vectors inside index:", index.ntotal)


# # ==========================================================
# # 6. Search using FAISS
# # ==========================================================

# start = time.perf_counter()

# faiss_scores, faiss_indices = index.search(
#     query_vector,
#     TOP_K
# )

# faiss_search_time = time.perf_counter() - start

# print(f"\nFAISS search time: {faiss_search_time:.6f} seconds")


# # ==========================================================
# # 7. Display results
# # ==========================================================

# print("\n" + "=" * 70)
# print("FAISS TOP RESULTS")
# print("=" * 70)

# for rank, (score, index_id) in enumerate(
#     zip(faiss_scores[0], faiss_indices[0]),
#     start=1
# ):
#     title = metadata.iloc[index_id][TEXT_COLUMN]

#     print(f"\n{rank}. Article index: {index_id}")
#     print(f"   Score: {score:.6f}")
#     print(f"   Title: {title}")


# # ==========================================================
# # 8. NumPy brute-force comparison
# # ==========================================================

# def cosine_sim_bruteforce(query_vec, all_vecs):
#     query_norm = query_vec / np.linalg.norm(query_vec)

#     all_norm = (
#         all_vecs
#         / np.linalg.norm(all_vecs, axis=1, keepdims=True)
#     )

#     return all_norm @ query_norm


# start = time.perf_counter()

# numpy_scores = cosine_sim_bruteforce(
#     query_vector[0],
#     embeddings
# )

# numpy_top_indices = np.argsort(
#     numpy_scores
# )[-TOP_K:][::-1]

# numpy_search_time = time.perf_counter() - start


# print("\n" + "=" * 70)
# print("NUMPY BRUTE-FORCE COMPARISON")
# print("=" * 70)

# print(f"NumPy search time: {numpy_search_time:.6f} seconds")

# print("\nNumPy top indices:")
# print(numpy_top_indices)

# print("\nFAISS top indices:")
# print(faiss_indices[0])


# # ==========================================================
# # 9. Compare top results
# # ==========================================================

# faiss_set = set(faiss_indices[0])
# numpy_set = set(numpy_top_indices)

# common_results = faiss_set.intersection(numpy_set)

# print("\n" + "=" * 70)
# print("RESULT COMPARISON")
# print("=" * 70)

# print("Common results:", len(common_results))
# print(f"Out of top-{TOP_K} results")

# if faiss_set == numpy_set:
#     print("Result sets match.")
# else:
#     print("Result sets differ.")
import time
import numpy as np
import pandas as pd
import faiss


# ==========================================================
# 1. Load original embeddings
# ==========================================================

embeddings = np.load("article_embeddings.npy").astype("float32")
metadata = pd.read_csv("article_metadata.csv")

print("Original embeddings shape:", embeddings.shape)


# ==========================================================
# 2. Create 500,000-vector corpus
# ==========================================================

big_embeddings = np.tile(
    embeddings,
    (100, 1)
).astype("float32")

print("Big embeddings shape:", big_embeddings.shape)


# ==========================================================
# 3. Normalize embeddings
# ==========================================================

faiss.normalize_L2(big_embeddings)

print("Embeddings normalized.")


# ==========================================================
# 4. Create HNSW index
# ==========================================================

dim = big_embeddings.shape[1]

index = faiss.IndexHNSWFlat(
    dim,
    32
)

print("\nFAISS HNSW index created.")
print("Dimension:", dim)
print("HNSW M:", 32)


# ==========================================================
# 5. Build index
# ==========================================================

start = time.perf_counter()

index.add(big_embeddings)

index_build_time = time.perf_counter() - start

print(f"\nIndex build time: {index_build_time:.6f} seconds")
print("Vectors in index:", index.ntotal)


# ==========================================================
# 6. Select query
# ==========================================================

query_index = 0

query_vector = big_embeddings[
    query_index:query_index + 1
]


# ==========================================================
# 7. HNSW search
# ==========================================================

TOP_K = 10

start = time.perf_counter()

hnsw_scores, hnsw_indices = index.search(
    query_vector,
    TOP_K
)

hnsw_search_time = time.perf_counter() - start

print(
    f"\nHNSW search time: "
    f"{hnsw_search_time:.6f} seconds"
)


# ==========================================================
# 8. Display HNSW results
# ==========================================================

print("\n" + "=" * 70)
print("HNSW TOP-10 RESULTS")
print("=" * 70)

for rank, (score, index_id) in enumerate(
    zip(hnsw_scores[0], hnsw_indices[0]),
    start=1
):
    original_index = index_id % len(embeddings)

    title = metadata.iloc[
        original_index
    ]["Title"]

    print(
        f"{rank}. Index: {index_id} | "
        f"Original index: {original_index}"
    )
    print(f"   Score: {score:.6f}")
    print(f"   Title: {title}")


# ==========================================================
# 9. Exact NumPy search on SAME 500K corpus
# ==========================================================

query = big_embeddings[0]

start = time.perf_counter()

exact_scores = big_embeddings @ query

exact_top_indices = np.argsort(
    exact_scores
)[-TOP_K:][::-1]

exact_search_time = time.perf_counter() - start

print("\n" + "=" * 70)
print("EXACT NUMPY SEARCH")
print("=" * 70)

print(
    f"NumPy exact search time: "
    f"{exact_search_time:.6f} seconds"
)

print("\nExact top indices:")
print(exact_top_indices)


# ==========================================================
# 10. Compare HNSW vs exact search
# ==========================================================

hnsw_set = set(hnsw_indices[0])
exact_set = set(exact_top_indices)

common = hnsw_set.intersection(exact_set)

print("\n" + "=" * 70)
print("HNSW VS EXACT COMPARISON")
print("=" * 70)

print("HNSW top indices:")
print(hnsw_indices[0])

print("\nExact top indices:")
print(exact_top_indices)

print(f"\nCommon results: {len(common)}/{TOP_K}")


# ==========================================================
# 11. Compare with previous 500K baseline
# ==========================================================

previous_bruteforce_time = 1.682221

print("\n" + "=" * 70)
print("TIMING COMPARISON")
print("=" * 70)

print(
    f"Previous brute-force baseline: "
    f"{previous_bruteforce_time:.6f} seconds"
)

print(
    f"HNSW search: "
    f"{hnsw_search_time:.6f} seconds"
)

speedup = (
    previous_bruteforce_time /
    hnsw_search_time
)

print(
    f"\nHNSW speedup vs previous baseline: "
    f"{speedup:.2f}x"
)