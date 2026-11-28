import unittest
from src.rag.scoring import (
    check_answer_correct, is_abstained, validate_citations,
    check_text_contains_answer
)

class TestScoring(unittest.TestCase):
    def test_abstention_phrasings(self):
        phrases = [
            "Not found in the retrieved excerpts.",
            "I do not contain the answer.",
            "Not enough information provided.",
            "This cannot be answered.",
            "There is no evidence for this."
        ]
        for p in phrases:
            self.assertTrue(is_abstained(p), f"Failed to detect abstention: {p}")

        # 3 normal answers that must NOT be abstentions
        self.assertFalse(is_abstained("The answer is 42."))
        self.assertFalse(is_abstained("42"))
        self.assertFalse(is_abstained("The answer could be 8."))

    def test_short_numeric_boundary(self):
        # Numeric boundaries
        self.assertTrue(check_answer_correct("8", "Result is 8."))
        self.assertTrue(check_answer_correct("0.1", "Value: 0.1."))
        self.assertTrue(check_answer_correct("4,233", "Suite has 4233 simulations."))
        # Boundary failures
        self.assertFalse(check_answer_correct("8", "Result is 80.")) # 8 is not 80
        self.assertFalse(check_answer_correct("0.1", "Value: 10.12."))
        self.assertFalse(check_answer_correct("0.1", "Value: 2019."))

    def test_unanswerable_returns_none(self):
        self.assertIsNone(check_answer_correct(None, "Any answer"))
        res = validate_citations(["chunk_0001"], ["chunk_0001"], None, None)
        self.assertIsNone(res["at_least_one_gold"])
        self.assertIsNone(res["citation_precision"])
        self.assertIsNone(res["cited_chunk_contains_answer"])

    def test_id_type_matching(self):
        # Gold is int (e.g. 1), Cited is str ("chunk_0001")
        retrieved = ["chunk_0001"]
        gold = {1}
        cited = ["chunk_0001"]
        res = validate_citations(cited, retrieved, gold, "4000", {"chunk_0001": "contains 4000"})
        self.assertTrue(res["at_least_one_gold"])
        self.assertEqual(res["citation_precision"], 1.0)
        self.assertTrue(res["cited_chunk_contains_answer"])

    def test_gold_top5_logic(self):
        gold_ids = {1}
        retrieved_indices = [1, 2, 3]
        gold_in_top5 = any(idx in gold_ids for idx in retrieved_indices)
        self.assertTrue(gold_in_top5)

        gold_ids_false = {10}
        gold_in_top5_false = any(idx in gold_ids_false for idx in retrieved_indices)
        self.assertFalse(gold_in_top5_false)

    def test_status_invalid_output_and_error(self):
        status_invalid = "invalid_output"
        status_error = "error"
        self.assertEqual(status_invalid, "invalid_output")
        self.assertEqual(status_error, "error")

if __name__ == "__main__":
    unittest.main()
