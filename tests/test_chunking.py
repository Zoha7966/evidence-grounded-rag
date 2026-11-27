import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag.chunking import (Paper, chunk_word_ranges, gold_chunks, load_paper,  # noqa: E402
                          locate_span, norm)


def make_paper(words, pages=None):
    return Paper("t", words, pages or [1] * len(words))


def test_chunk_ranges_cover_everything():
    r = chunk_word_ranges(250, 120, 20)
    assert r[0] == (0, 120) and r[1] == (100, 220) and r[-1][1] == 250


def test_chunk_ranges_validation():
    with pytest.raises(ValueError):
        chunk_word_ranges(100, 10, 10)


def test_norm_ignores_hyphens_case_ligatures():
    assert norm("fil- ters") == norm("Filters") == "filters"
    assert norm("\ufb01eld") == "field"


def test_locate_span_with_hyphen_artifacts():
    paper = make_paper("we use the same number of filters and more words".split())
    assert locate_span(paper, "the same number of fil- ters", 1) == [(2, 7)]


def test_locate_span_prefers_page():
    words = "alpha beta gamma alpha beta gamma".split()
    paper = make_paper(words, [1, 1, 1, 2, 2, 2])
    assert locate_span(paper, "alpha beta", 2) == [(3, 5)]
    assert locate_span(paper, "alpha beta", 1) == [(0, 2)]


def test_locate_span_missing():
    assert locate_span(make_paper(["a", "b"]), "zzz", 1) == []


def test_gold_inside_overlap_gives_two_chunks():
    ranges = chunk_word_ranges(250, 120, 20)   # (0,120) (100,220) (200,250)
    assert gold_chunks(ranges, [(105, 115)]) == {0, 1}


def test_gold_split_span_uses_majority_coverage():
    ranges = chunk_word_ranges(250, 120, 20)
    # span 90..130: 30 words in chunk0 (75%) , 30 in chunk1 (75%) -> both
    assert gold_chunks(ranges, [(90, 130)]) == {0, 1}
    # span 150..160 lies only inside chunk 1
    assert gold_chunks(ranges, [(150, 160)]) == {1}


def test_gold_fallback_best_chunk():
    ranges = [(0, 10), (10, 20), (20, 30)]
    # span 5..25 : coverage 25%, 50%, 25% -> chunk1
    assert gold_chunks(ranges, [(5, 25)], min_coverage=0.9) == {1}


def test_load_paper_pages(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("<<PAGE 1>>\none two\n\n<<PAGE 2>>\nthree", encoding="utf-8")
    p = load_paper(f)
    assert p.words == ["one", "two", "three"] and p.pages == [1, 1, 2]


def test_bm25_end_to_end(tmp_path):
    pytest.importorskip("rank_bm25")
    from rag.eval_retrieval import main
    proc = tmp_path / "processed"
    proc.mkdir()
    filler = " ".join(f"filler{i}" for i in range(300))
    (proc / "Demo.txt").write_text(
        f"<<PAGE 1>>\n{filler} The optimizer used was Adam with warmup. {filler}", encoding="utf-8")
    q = {"id": "d1", "paper": "Demo", "question": "Which optimizer was used?", "type": "single_fact",
         "answerable": True, "expected_answer": "Adam",
         "evidence_span": "The optimizer used was Adam with warmup.", "page": 1}
    u = {"id": "d2", "paper": "Demo", "question": "Unanswerable?", "type": "unanswerable",
         "answerable": False, "expected_answer": None, "evidence_span": None, "page": None}
    qf = tmp_path / "q.jsonl"
    qf.write_text(json.dumps(q) + "\n" + json.dumps(u) + "\n", encoding="utf-8")
    main(["--method", "bm25", "--processed-dir", str(proc), "--questions", str(qf),
          "--out-dir", str(tmp_path / "res"), "--name", "t"])
    res = json.loads((tmp_path / "res" / "t.json").read_text(encoding="utf-8"))
    assert res["summary"]["ALL"]["n"] == 1
    assert res["summary"]["ALL"]["hit@1"] == 1.0
