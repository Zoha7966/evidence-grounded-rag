import pytest
from src.rag.scoring import check_answer_correct

@pytest.mark.parametrize("expected, predicted, expected_result", [
    # Must be True
    ("8", "layer-8", True),
    ("8", "ResNet-8", True),
    ("8", "8-head attention", True),
    ("8", "8 heads", True),
    ("152", "152-layer", True),
    ("0.1", "dropout of 0.1", True),
    ("3.57%", "3.57%", True),
    # Must be False
    ("8", "1.8", False),
    ("8", "18", False),
    ("0.1", "01", False),
])
def test_check_answer_sign(expected, predicted, expected_result):
    assert check_answer_correct(expected, predicted) == expected_result
