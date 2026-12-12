import pytest
import json
from pathlib import Path
from src.rag.generation import parse_args, resolve_paths, check_overwrite, load_questions
from src.rag.eval_retrieval import strip_prefix

def test_defaults():
    args = parse_args([])
    questions_path, out_path = resolve_paths(args, out_dir=Path("results"))
    assert questions_path == Path("data/eval/questions.jsonl")
    assert out_path == Path("results/gen_bm25.json")

def test_retriever_hybrid():
    args = parse_args(["--retriever", "hybrid"])
    questions_path, out_path = resolve_paths(args, out_dir=Path("results"))
    assert out_path == Path("results/gen_hybrid.json")

def test_custom_questions_and_name(tmp_path):
    custom_q = tmp_path / "new.jsonl"
    custom_q.write_text("{}")
    args = parse_args(["--questions", str(custom_q), "--out-name", "new_bm25"])
    questions_path, out_path = resolve_paths(args, out_dir=Path("results"))
    assert questions_path == custom_q
    assert out_path == Path("results/new_bm25.json")

def test_check_overwrite(tmp_path):
    existing_file = tmp_path / "exists.json"
    existing_file.write_text("data")
    non_existing = tmp_path / "not_exists.json"

    # Existing, force=False -> raises
    with pytest.raises(FileExistsError):
        check_overwrite(existing_file, force=False)

    # Existing, force=True -> ok
    check_overwrite(existing_file, force=True)

    # Non-existing, force=False -> ok
    check_overwrite(non_existing, force=False)

def test_load_questions(tmp_path):
    q_file = tmp_path / "qs.jsonl"
    q_file.write_text('{"id": "1"}\n\n{"id": "2"}\n')
    qs = load_questions(q_file)
    assert len(qs) == 2
    assert qs[0]["id"] == "1"
    assert qs[1]["id"] == "2"

def test_strip_prefix_behavior():
    # 1. Unchanged question
    q1 = "How much did the 8 NVIDIA P100 GPUs cost in total in USD?"
    assert strip_prefix(q1) == q1

    # 2. Stripping "In the ResNet paper, "
    q2 = "In the ResNet paper, what is the weight decay used?"
    # We check the real function's behavior
    stripped = strip_prefix(q2)
    assert stripped == "what is the weight decay used?"

import os as _os
import pytest as _pytest


@_pytest.mark.skipif(
    not _os.path.exists("data/processed/Attention_is_all_you_need.txt"),
    reason="needs the paper text in data/processed (not in the repository)",
)
def test_run_evaluation_no_ollama(tmp_path, monkeypatch):
    from src.rag.generation import run_evaluation

    # 1. Create a dummy questions file with 2 unanswerable records
    q_file = tmp_path / "unans.jsonl"
    q_file.write_text(
        '{"id": "new_001", "paper": "Attention_is_all_you_need", "question": "q1", "type": "unanswerable", "answerable": false, "expected_answer": null, "evidence_span": null, "page": null}\n'
        '\n'
        '{"id": "new_002", "paper": "Attention_is_all_you_need", "question": "q2", "type": "unanswerable", "answerable": false, "expected_answer": null, "evidence_span": null, "page": null}\n'
    )

    # 2. Stub call_ollama
    def mock_call_ollama(prompt):
        return {
            "raw": '{"answer": "Not found in the retrieved excerpts.", "sources": []}',
            "error": None,
            "latency": 0.1,
            "prompt_eval_count": 10,
            "eval_count": 5
        }

    monkeypatch.setattr("src.rag.generation.call_ollama", mock_call_ollama)

    # 3. Run evaluation
    # Paper file must exist in data/processed for real load_paper to work if it's called
    # But run_evaluation uses Path("data/processed") hardcoded...

    out_dir = tmp_path / "results"
    run_evaluation(
        retriever_type="bm25",
        questions_path=q_file,
        name_override="x",
        force=True,
        out_dir=out_dir
    )

    # 4. Assertions
    out_json = out_dir / "x.json"
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["per_question"]) == 2
    assert data["per_question"][0]["id"] == "new_001"
    assert data["per_question"][1]["id"] == "new_002"
