"""Retrieval metrics. Each function takes the ranked list of retrieved chunk ids
and the set of relevant chunk ids for ONE question; average over questions outside."""
from typing import Sequence, Set


def recall_at_k(retrieved: Sequence, relevant: Set, k: int) -> float:
    """Fraction of relevant chunks found in the top-k. Undefined (0.0) if no relevant chunks."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def precision_at_k(retrieved: Sequence, relevant: Set, k: int) -> float:
    """Fraction of the top-k that is relevant."""
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / k


def hit_at_k(retrieved: Sequence, relevant: Set, k: int) -> float:
    """1.0 if at least one relevant chunk is in the top-k (retrieval success)."""
    return 1.0 if set(retrieved[:k]) & set(relevant) else 0.0


def reciprocal_rank(retrieved: Sequence, relevant: Set) -> float:
    """1/rank of the first relevant chunk, 0.0 if none retrieved."""
    for rank, cid in enumerate(retrieved, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0
