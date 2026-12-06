"""Model call and scoring logic for generation evaluation."""
from __future__ import annotations
import json
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import TypedDict, Any, Protocol

class ModelOutput(TypedDict):
    answer: str
    sources: list[str]
    raw: str
    status: str  # "answered", "abstained", "invalid_output", "error"

class ModelInterface(Protocol):
    def call(self, prompt: str) -> dict[str, Any]: ...

def _parse_numeric(s: str) -> Decimal | None:
    """Parse a purely numeric string (with optional sign, thousands commas, decimal part, trailing %) into Decimal."""
    s_clean = s.strip()
    if not s_clean:
        return None
    if s_clean.endswith("%"):
        s_clean = s_clean[:-1].strip()
    # Check purely numeric pattern: optional sign, digits with optional thousands commas (comma followed by exactly 3 digits), optional decimal part
    if not re.match(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$", s_clean):
        return None
    try:
        return Decimal(s_clean.replace(",", ""))
    except InvalidOperation:
        return None

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^a-z0-9]", "", s)

def is_abstained(answer: str) -> bool:
    """Detect if the model abstained."""
    text = answer.lower()
    patterns = [
        r"not found in the retrieved excerpts",
        r"do not contain",
        r"not enough information",
        r"cannot be answered",
        r"no evidence",
    ]
    if any(re.search(p, text) for p in patterns):
        return True
    return False

SHORT_ANSWER_MAX_CHARS = 4  # corresponds to original < 5

def check_answer_correct(expected: str | None, predicted: str) -> bool | None:
    """Proxy for correctness. Returns None for unanswerable questions."""
    if expected is None:
        return None

    expected_dec = _parse_numeric(expected)
    if expected_dec is not None:
        # Extract numeric tokens from predicted keeping numbers like 1.8, 42.33, 4,233 as one token
        pred_tokens = re.findall(r"(?<![A-Za-z0-9.,])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", predicted)
        for pt in pred_tokens:
            pt_clean = pt.replace(",", "")
            try:
                if Decimal(pt_clean) == expected_dec:
                    return True
            except InvalidOperation:
                continue
        return False

    n_expected = norm(expected)
    if not n_expected:
        return None

    if len(n_expected) <= SHORT_ANSWER_MAX_CHARS:
        # Strict word boundary match for short answers / numbers
        # Boundary: not preceded/followed by letters, digits, or decimal/thousands separators
        pattern = r"(?<![A-Za-z0-9])(?<![0-9][.,])" + re.escape(expected) + r"(?![A-Za-z0-9])(?![.,][0-9])"
        if re.search(pattern, predicted, re.IGNORECASE):
            return True
        # Check token split match in predicted
        # Ensure token extraction respects decimal and thousands separators
        pred_tokens = re.findall(r"[0-9]+(?:[.,][0-9]+)*|[a-z]+", predicted.lower())
        if n_expected in [norm(t) for t in pred_tokens]:
            return True
        return False

    # Normalized containment for longer expected answers
    return n_expected in norm(predicted)

def check_text_contains_answer(expected: str | None, text: str) -> bool | None:
    """Check if a text chunk contains the expected answer."""
    return check_answer_correct(expected, text)

def validate_citations(
    cited_ids: list[str],
    retrieved_ids: list[str],
    gold_ids: set[int] | None,
    expected_answer: str | None = None,
    retrieved_texts_map: dict[str, str] | None = None
) -> dict[str, Any]:
    """Check citation correctness. For unanswerable questions, metrics are None."""
    if gold_ids is None or expected_answer is None:
        return {
            "at_least_one_gold": None,
            "citation_precision": None,
            "valid_cited_ids": [],
            "cited_chunk_contains_answer": None
        }

    # Convert gold ids to strings for comparison (e.g. 31 -> chunk_0031)
    gold_ids_str = {f"chunk_{i:04d}" for i in gold_ids}

    valid_citations = [c for c in cited_ids if c in retrieved_ids]
    citation_at_least_one_gold = any(c in gold_ids_str for c in valid_citations)
    citation_precision = len([c for c in valid_citations if c in gold_ids_str]) / len(cited_ids) if cited_ids else 0.0

    # Lenient citation metric: does any cited chunk's text contain the expected answer?
    cited_chunk_contains_ans = False
    if retrieved_texts_map:
        for c in valid_citations:
            chunk_text = retrieved_texts_map.get(c, "")
            if check_text_contains_answer(expected_answer, chunk_text):
                cited_chunk_contains_ans = True
                break

    return {
        "at_least_one_gold": citation_at_least_one_gold,
        "citation_precision": citation_precision,
        "valid_cited_ids": valid_citations,
        "cited_chunk_contains_answer": cited_chunk_contains_ans
    }
