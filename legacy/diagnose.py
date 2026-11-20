# import re
# import chromadb

# client = chromadb.PersistentClient(path="./chroma_rag")
# col = client.get_collection("attention_paper_small")
# print("chunks:", col.count())
# print("config:", getattr(col, "configuration", None) or col.metadata)

# data = col.get(include=["documents"])
# docs = dict(zip(data["ids"], data["documents"]))

# targets = {
#     "How many attention heads does the base model use?": [r"h\s*=\s*8"],
#     "What is the model dimension d_model?": [r"512"],
#     "What is the feed-forward inner-layer dimensionality?": [r"2048"],
# }

# for question, patterns in targets.items():
#     gold = [cid for cid, text in docs.items()
#             if any(re.search(p, text) for p in patterns)]
#     res = col.query(query_texts=[question], n_results=col.count(),
#                     include=["distances"])
#     ranking = res["ids"][0]
#     print("\nQ:", question)
#     print("chunks containing the keyword:", gold)
#     for g in gold:
#         print(f"  {g} -> rank {ranking.index(g) + 1} of {len(ranking)}")
import chromadb
col = chromadb.PersistentClient(path="./chroma_rag").get_collection("attention_paper_small")
data = col.get(ids=["chunk_0017", "chunk_0021", "chunk_0038"], include=["documents"])
for i, d in zip(data["ids"], data["documents"]):
    print("\n==", i, "==\n", d)