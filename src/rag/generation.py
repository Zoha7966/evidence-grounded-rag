"""Generation and abstention evaluation main script."""
from __future__ import annotations
import argparse
import csv
import json
import random
import re
import requests
import time
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.chunking import load_paper, chunk_word_ranges, chunk_texts, locate_span, gold_chunks
from rag.eval_retrieval import make_retriever, strip_prefix
from rag.scoring import check_answer_correct, check_text_contains_answer, is_abstained, validate_citations, norm

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:1.5b"
SEED = 42

PROMPT_TEMPLATE = """You are a careful research assistant answering questions about a research paper.

RULES:
1. Answer using ONLY the supplied excerpts.
2. Do not use outside knowledge or guess.
3. If the excerpts do not contain enough evidence to answer, use exactly this answer:
   "Not found in the retrieved excerpts."
   and return an empty sources list.
4. Do not answer from your general knowledge.
5. Cite only exact CHUNK IDs shown in the context (format: chunk_XXXX).
6. Include only chunks that directly support your answer.
7. Return valid JSON with exactly these fields:
   "answer": string
   "sources": list of strings

QUESTION:
{question}

RETRIEVED EXCERPTS:
{context}"""

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", choices=["bm25", "hybrid"], default="bm25")
    parser.add_argument("--questions", default="data/eval/questions.jsonl")
    parser.add_argument("--out-name", default=None)
    parser.add_argument("--force", action="store_true", default=False)
    return parser.parse_args(argv)

def resolve_paths(args: argparse.Namespace, out_dir: Path | str = Path("results")) -> tuple[Path, Path]:
    questions_path = Path(args.questions)
    name = args.out_name or f"gen_{args.retriever}"
    out_path = Path(out_dir) / f"{name}.json"
    return questions_path, out_path

def check_overwrite(out_path: Path, force: bool) -> None:
    if out_path.exists() and not force:
        raise FileExistsError(f"Output file {out_path} already exists. Use --force to overwrite.")

def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

def call_ollama(prompt: str) -> dict:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": "Follow the evidence-only instructions. Return only valid JSON."},
            {"role": "user", "content": prompt}
        ],
        "format": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "sources": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["answer", "sources"]
        },
        "stream": False,
        "options": {
            "temperature": 0,
            "num_ctx": 4096,
            "seed": SEED
        }
    }

    t0 = time.time()
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=90)
        response.raise_for_status()
        data = response.json()
        latency = time.time() - t0

        raw_text = data.get("message", {}).get("content", "")
        prompt_eval_count = data.get("prompt_eval_count", 0)
        eval_count = data.get("eval_count", 0)

        return {
            "raw": raw_text,
            "error": None,
            "latency": latency,
            "prompt_eval_count": prompt_eval_count,
            "eval_count": eval_count
        }
    except Exception as e:
        return {
            "raw": "",
            "error": str(e),
            "latency": time.time() - t0,
            "prompt_eval_count": 0,
            "eval_count": 0
        }

def run_evaluation(
    retriever_type: str = "bm25",
    name_override: str | None = None,
    questions_path: str | Path = Path("data/eval/questions.jsonl"),
    force: bool = False,
    out_dir: str | Path = Path("results")
) -> None:
    out_dir_path = Path(out_dir)
    name = name_override or f"gen_{retriever_type}"
    out_path = out_dir_path / f"{name}.json"

    # Check overwrite BEFORE any retrieval or Ollama calls
    check_overwrite(out_path, force)

    print(f"Starting Generation Evaluation for: {name} (retriever: {retriever_type})")

    questions = load_questions(questions_path)

    # Build index once per paper
    by_paper = {}
    for q in questions:
        by_paper.setdefault(q["paper"], []).append(q)

    paper_indexes = {}
    print("Building paper indexes...")
    for paper_name in by_paper:
        path = Path("data/processed") / f"{paper_name}.txt"
        paper = load_paper(path)
        ranges = chunk_word_ranges(len(paper.words), 120, 20)
        texts = chunk_texts(paper, ranges)
        retriever = make_retriever(retriever_type, texts, paper_name)
        paper_indexes[paper_name] = {
            "paper": paper,
            "ranges": ranges,
            "texts": texts,
            "retriever": retriever
        }

    results = []

    for i, q in enumerate(questions, 1):
        p_info = paper_indexes[q["paper"]]
        paper = p_info["paper"]
        ranges = p_info["ranges"]
        retriever = p_info["retriever"]

        # Determine gold chunks if answerable
        gold_ids = None
        if q["answerable"]:
            located = locate_span(paper, q["evidence_span"], q["page"])
            gold_ids = gold_chunks(ranges, located, 0.5)

        # Retrieval
        search_q = strip_prefix(q["question"])
        top5_indices = retriever.rank(search_q, 5)
        retrieved_chunk_ids = [f"chunk_{idx:04d}" for idx in top5_indices]

        retrieved_texts_map = {f"chunk_{idx:04d}": p_info['texts'][idx] for idx in top5_indices}

        gold_in_top5 = None
        answer_in_context = None

        if q["answerable"]:
            gold_in_top5 = any(idx in gold_ids for idx in top5_indices) if gold_ids else False
            answer_in_context = any(check_text_contains_answer(q["expected_answer"], text) for text in retrieved_texts_map.values())

        # Context build
        context_parts = []
        for idx in top5_indices:
            context_parts.append(f"CHUNK ID: chunk_{idx:04d}\nTEXT: {p_info['texts'][idx]}")
        context_str = "\n\n---\n\n".join(context_parts)

        prompt = PROMPT_TEMPLATE.format(question=q["question"], context=context_str)

        # Generation call
        res = call_ollama(prompt)

        status = "answered"
        parsed_answer = ""
        cited_sources = []

        if res["error"]:
            status = "error"
        else:
            try:
                data = json.loads(res["raw"])
                parsed_answer = data.get("answer", "")
                cited_sources = data.get("sources", [])

                if is_abstained(parsed_answer):
                    status = "abstained"
                else:
                    status = "answered"
            except Exception:
                status = "invalid_output"

        # Citation metrics & correctness
        is_correct = None
        citation_info = {
            "at_least_one_gold": None,
            "citation_precision": None,
            "valid_cited_ids": [],
            "cited_chunk_contains_answer": None
        }

        if q["answerable"]:
            if status == "answered":
                is_correct = check_answer_correct(q["expected_answer"], parsed_answer)
                citation_info = validate_citations(cited_sources, retrieved_chunk_ids, gold_ids, q["expected_answer"], retrieved_texts_map)
            elif status == "abstained":
                is_correct = False
                citation_info = validate_citations([], retrieved_chunk_ids, gold_ids, q["expected_answer"], retrieved_texts_map)
            elif status == "invalid_output":
                is_correct = False
                citation_info = validate_citations([], retrieved_chunk_ids, gold_ids, q["expected_answer"], retrieved_texts_map)

        rec = {
            "id": q["id"],
            "paper": q["paper"],
            "question": q["question"],
            "answerable": q["answerable"],
            "expected_answer": q["expected_answer"],
            "evidence_span": q["evidence_span"],
            "retriever": retriever_type,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "gold_in_top5": gold_in_top5,
            "answer_in_context": answer_in_context,
            "raw_model_output": res["raw"],
            "parsed_answer": parsed_answer,
            "cited_chunk_ids": cited_sources,
            "status": status,
            "error_message": res["error"],
            "is_correct_proxy": is_correct,
            "citation_info": citation_info,
            "latency_seconds": round(res["latency"], 2),
            "prompt_eval_count": res["prompt_eval_count"],
            "eval_count": res["eval_count"]
        }
        results.append(rec)
        print(f"[{i}/{len(questions)}] Question {q['id']} ({q['paper']}) -> Status: {status}")

    # Save detailed JSON
    out_dir_path.mkdir(exist_ok=True, parents=True)

    config_data = {
        "model": OLLAMA_MODEL,
        "temperature": 0,
        "num_ctx": 4096,
        "seed": SEED,
        "retriever": retriever_type,
        "chunk_size": 120,
        "overlap": 20,
        "top_k": 5,
        "prompt_template": PROMPT_TEMPLATE
    }

    full_output = {
        "config": config_data,
        "per_question": results
    }

    out_path.write_text(json.dumps(full_output, indent=2), encoding="utf-8")

    # Generate Summary File
    ans_q = [r for r in results if r["answerable"]]
    unans_q = [r for r in results if not r["answerable"]]

    errors = [r for r in results if r["status"] == "error"]

    ans_correct = [r for r in ans_q if r["is_correct_proxy"] is True]
    ans_abstained = [r for r in ans_q if r["status"] == "abstained"]

    unans_abstained = [r for r in unans_q if r["status"] == "abstained"]
    unans_answered = [r for r in unans_q if r["status"] == "answered"]

    gold_top5_true = [r for r in ans_q if r["gold_in_top5"] is True]
    gold_top5_false = [r for r in ans_q if r["gold_in_top5"] is False]

    gold_top5_true_correct = [r for r in gold_top5_true if r["is_correct_proxy"] is True]
    gold_top5_false_correct = [r for r in gold_top5_false if r["is_correct_proxy"] is True]

    ans_in_ctx_true = [r for r in ans_q if r["answer_in_context"] is True]

    cited_contains_ans_true = [r for r in ans_q if r["citation_info"]["cited_chunk_contains_answer"] is True]
    cited_at_least_one_gold_true = [r for r in ans_q if r["citation_info"]["at_least_one_gold"] is True]

    short_ans_q = [r for r in ans_q if r["expected_answer"] and len(norm(r["expected_answer"])) < 5]

    summary = {
        "total_questions": len(results),
        "error_count": f"{len(errors)}/{len(results)}",
        "answerable_metrics": {
            "count": len(ans_q),
            "correct_proxy": f"{len(ans_correct)}/{len(ans_q)}",
            "over_abstention": f"{len(ans_abstained)}/{len(ans_q)}",
            "gold_in_top5_count": f"{len(gold_top5_true)}/{len(ans_q)}",
            "answer_in_context_count": f"{len(ans_in_ctx_true)}/{len(ans_q)}",
            "gold_in_top5_true_correct": f"{len(gold_top5_true_correct)}/{len(gold_top5_true)}" if gold_top5_true else "0/0",
            "gold_in_top5_false_correct": f"{len(gold_top5_false_correct)}/{len(gold_top5_false)}" if gold_top5_false else "0/0",
            "citation_at_least_one_gold": f"{len(cited_at_least_one_gold_true)}/{len(ans_q)}",
            "cited_chunk_contains_answer": f"{len(cited_contains_ans_true)}/{len(ans_q)}",
            "citation_precision_description": "fraction of cited chunks that are gold chunks",
            "short_answers_count": f"{len(short_ans_q)}/{len(ans_q)}",
            "caveat_note": "answer_in_context and cited_chunk_contains_answer are lenient and noisy for answers shorter than 5 characters."
        },
        "unanswerable_metrics": {
            "count": len(unans_q),
            "abstention_accuracy": f"{len(unans_abstained)}/{len(unans_q)}",
            "false_answer_rate": f"{len(unans_answered)}/{len(unans_q)}"
        }
    }

    (out_dir_path / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Stratified Manual Grading CSV (~12 answerable + all 8 unanswerable = 20)
    random.seed(SEED)
    sampled_ans = random.sample(ans_q, min(12, len(ans_q)))
    sampled = sampled_ans + unans_q

    csv_path = out_dir_path / f"{name}_manual_grading.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "paper", "question", "answerable", "expected_answer", "parsed_answer", "status", "manual_correct", "manual_supported", "notes"])
        for r in sampled:
            writer.writerow([r["id"], r["paper"], r["question"], r["answerable"], r["expected_answer"], r["parsed_answer"], r["status"], "", "", ""])

    print(f"Finished evaluation! Saved to {out_path}, {out_dir_path / f'{name}_summary.json'}, and {csv_path}")

if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        retriever_type=args.retriever,
        name_override=args.out_name,
        questions_path=args.questions,
        force=args.force
    )
