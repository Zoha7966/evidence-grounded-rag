import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag.compare_runs import sign_test_p  # noqa: E402
from rag.eval_retrieval import rrf_fuse, strip_prefix  # noqa: E402


def test_rrf_fuse_order():
    assert rrf_fuse([[1, 2, 3], [3, 1, 4]]) == [1, 3, 2, 4]


def test_rrf_single_ranker_keeps_order():
    assert rrf_fuse([[5, 4, 9]]) == [5, 4, 9]


def test_sign_test_known_value():
    assert abs(sign_test_p(8, 2) - 0.109375) < 1e-9
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 5) == 1.0


def test_strip_prefix():
    assert strip_prefix("In the ResNet paper, what is the depth?") == "what is the depth?"
    assert strip_prefix("In the CAMELS project paper, what is X?") == "what is X?"
    assert strip_prefix("How many parameters does GPT-4 have?") == "How many parameters does GPT-4 have?"
    assert strip_prefix("In this work, nothing changes.") == "In this work, nothing changes."
