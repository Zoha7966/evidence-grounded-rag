import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag.metrics import recall_at_k, precision_at_k, hit_at_k, reciprocal_rank


def test_recall():
    assert recall_at_k([1, 2, 3], {2, 9}, 3) == 0.5


def test_precision():
    assert precision_at_k([1, 2, 3, 4], {2, 4}, 4) == 0.5


def test_hit():
    assert hit_at_k([5, 6], {6}, 1) == 0.0
    assert hit_at_k([5, 6], {6}, 2) == 1.0


def test_mrr():
    assert reciprocal_rank([7, 8, 9], {9}) == 1 / 3
    assert reciprocal_rank([7, 8], {1}) == 0.0


def test_empty_relevant():
    assert recall_at_k([1], set(), 1) == 0.0
