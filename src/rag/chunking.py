"""Chunking and gold-label logic for retrieval evaluation.

Gold rule (document this in the report): a chunk is "relevant" for a question if it
covers at least `min_coverage` (default 50%) of the words of the question's
evidence_span. If no chunk reaches that, the single best-covering chunk is used.
Matching ignores case, spaces, hyphens and ligatures (same normalisation as the
question validator), so labels survive changes to the text cleaning.
"""
from __future__ import annotations

import bisect
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^a-z0-9]", "", s)


@dataclass
class Paper:
    name: str
    words: list[str]
    pages: list[int]  # page number of every word


def load_paper(path) -> Paper:
    """Read data/processed/<paper>.txt (pages separated by <<PAGE n>> markers)."""
    path = Path(path)
    parts = re.split(r"<<PAGE (\d+)>>", path.read_text(encoding="utf-8"))
    words: list[str] = []
    pages: list[int] = []
    for i in range(1, len(parts), 2):
        page_words = parts[i + 1].split()
        words.extend(page_words)
        pages.extend([int(parts[i])] * len(page_words))
    return Paper(path.stem, words, pages)


def chunk_word_ranges(n_words: int, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Word-index ranges (start, end_exclusive) of fixed-size overlapping chunks."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap.")
    step = chunk_size - overlap
    ranges = []
    for start in range(0, n_words, step):
        end = min(start + chunk_size, n_words)
        ranges.append((start, end))
        if end == n_words:
            break
    return ranges


def chunk_texts(paper: Paper, ranges: list[tuple[int, int]]) -> list[str]:
    return [" ".join(paper.words[s:e]) for s, e in ranges]


def locate_span(paper: Paper, span: str, page: int | None) -> list[tuple[int, int]]:
    """Word ranges (start, end_exclusive) where `span` occurs, preferring `page`."""
    keys = [norm(w) for w in paper.words]
    ends: list[int] = []
    total = 0
    for k in keys:
        total += len(k)
        ends.append(total)
    concat = "".join(keys)
    target = norm(span)
    if not target:
        return []
    hits: list[tuple[int, int]] = []
    pos = concat.find(target)
    while pos != -1:
        w0 = bisect.bisect_right(ends, pos)
        w1 = bisect.bisect_right(ends, pos + len(target) - 1)
        hits.append((w0, w1 + 1))
        pos = concat.find(target, pos + 1)
    if page is not None:
        on_page = [h for h in hits if paper.pages[h[0]] == page or paper.pages[h[1] - 1] == page]
        if on_page:
            return on_page
    return hits


def gold_chunks(chunk_ranges, word_ranges, min_coverage: float = 0.5) -> set[int]:
    """Indices of chunks that cover >= min_coverage of an evidence span's words."""
    gold: set[int] = set()
    for ws, we in word_ranges:
        n = we - ws
        coverage = [max(0, min(we, ce) - max(ws, cs)) / n for cs, ce in chunk_ranges]
        best = max(coverage) if coverage else 0.0
        if best == 0:
            continue
        picked = {i for i, c in enumerate(coverage) if c >= min_coverage}
        gold |= picked or {coverage.index(best)}
    return gold
