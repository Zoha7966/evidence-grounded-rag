import pytest
from src.rag.scoring import check_answer_correct

@pytest.mark.parametrize("expected, predicted, expected_result", [
    # Must be False (wrong numbers)
    ("3.57%", "35.7", False),
    ("3.57%", "357", False),
    ("4,233", "42.33", False),
    ("0.1", "01", False),
    ("8", "1.8", False),
    # Must be True (formatting differences only)
    ("3.57%", "3.57", True),
    ("3.57%", "3.57%", True),
    ("4,233", "4233", True),
    ("4,233", "4,233", True),
    ("0.1", "0.1", True),
    ("8", "8 heads", True),
])
def test_check_answer_correct(expected, predicted, expected_result):
    assert check_answer_correct(expected, predicted) == expected_result
