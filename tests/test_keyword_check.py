import pytest
from src.rag.keyword_check import count_matches, context_snippets

def test_count_matches():
    text = "The quick brown fox jumps over the lazy dog. The quick brown fox."
    assert count_matches(text, "quick") == 2
    assert count_matches(text, "Fox") == 2
    assert count_matches(text, "lazy") == 1
    assert count_matches(text, "nonexistent") == 0

def test_context_snippets():
    text = "The quick brown fox jumps over the lazy dog. The quick brown fox."
    snippets = context_snippets(text, "fox", width=10, max_n=3)
    assert len(snippets) == 2
    assert all("fox" in s.lower() for s in snippets)
    assert len(context_snippets(text, "fox", width=10, max_n=1)) == 1
