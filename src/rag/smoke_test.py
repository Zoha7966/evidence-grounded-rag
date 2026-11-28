"""Smoke test script for running the generation pipeline on 3 specific questions."""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.chunking import load_paper, chunk_word_ranges, chunk_texts, locate_span, gold_chunks
from rag.eval_retrieval import make_retriever, strip_prefix
from rag.generation import call_ollama, PROMPT_TEMPLATE
from rag.scoring import check_answer_correct, is_abstained, validate_citations

def run_smoke_test():
    target_ids = {"atte_005", "cams_001", "atte_008"}
    questions = [json.loads(l) for l in Path("data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    target_questions = [q for q in questions if q["id"] in target_ids]

    # Build paper indexes
    by_paper = {}
    for q in questions:
        by_paper.setdefault(q["paper"], []).append(q)

    paper_indexes = {}
    for paper_name in by_paper:
        path = Path("data/processed") / f"{paper_name}.txt"
        paper = load_paper(path)
        ranges = chunk_word_ranges(len(paper.words), 120, 20)
        texts = chunk_texts(paper, ranges)
        retriever = make_retriever("bm25", texts, paper_name)
        paper_indexes[paper_name] = {
            "paper": paper,
            "ranges": ranges,
            "texts": texts,
            "retriever": retriever
        }

    for q in target_questions:
        print("=" * 80)
        print(f"QUESTION ID: {q['id']} | PAPER: {q['paper']}")
        print(f"QUESTION TEXT: {q['question']}")
        print(f"ANSWERABLE: {q['answerable']} | EXPECTED ANSWER: {q['expected_answer']}")

        p_info = paper_indexes[q["paper"]]
        paper = p_info["paper"]
        ranges = p_info["ranges"]
        retriever = p_info["retriever"]

        gold_ids = set()
        if q["answerable"]:
            located = locate_span(paper, q["evidence_span"], q["page"])
            gold_ids = gold_chunks(ranges, located, 0.5)

        # Retrieval: question text used for retrieval has strip_prefix applied if applicable
        retrieval_query = strip_prefix(q["question"])
        top5_indices = retriever.rank(retrieval_query, 5)
        retrieved_chunk_ids = [f"chunk_{idx:04d}" for idx in top5_indices]

        gold_in_top5 = any(idx in gold_ids for idx in top5_indices) if q["answerable"] else False

        # Prompt build: prompt uses the original q["question"] text
        context_parts = []
        for idx in top5_indices:
            context_parts.append(f"CHUNK ID: chunk_{idx:04d}\nTEXT: {p_info['texts'][idx]}")
        context_str = "\n\n---\n\n".join(context_parts)

        prompt = PROMPT_TEMPLATE.format(question=q["question"], context=context_str)

        # Write prompt to file instead of trying to print Unicode
        if q["id"] == "atte_005":
            with open("prompt_atte_005.txt", "w", encoding="utf-8") as f:
                f.write("Question text for retrieval: " + retrieval_query + "\n")
                f.write("Question text in prompt: " + q["question"] + "\n\n")
                f.write("Full prompt text sent to model:\n")
                f.write(prompt)
                f.write("\n" + "-" * 40 + "\n")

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

        is_correct = False
        citation_info = {"at_least_one_gold": False, "citation_precision": 0.0, "valid_cited_ids": []}

        if status == "answered":
            if q["answerable"]:
                is_correct = check_answer_correct(q["expected_answer"], parsed_answer)
                citation_info = validate_citations(cited_sources, retrieved_chunk_ids, gold_ids)
        elif status == "abstained":
            if not q["answerable"]:
                is_correct = True

        # Print results
        print_results(q, retrieved_chunk_ids, gold_ids, gold_in_top5,
                       res["raw"], parsed_answer, cited_sources, status,
                       citation_info, is_correct, res["latency"],
                       res["prompt_eval_count"], res["eval_count"])

def print_results(q, retrieved_chunk_ids, gold_ids, gold_in_top5,
                  raw, parsed_answer, cited_sources, status,
                  citation_info, is_correct, latency,
                  prompt_eval_count, eval_count):
    print(f"\nRESULTS FOR {q['id']}:")
    print(f"  Retrieved chunk IDs: {retrieved_chunk_ids}")
    print(f"  Gold chunk IDs (int set): {gold_ids}")
    print(f"  Gold in top-5: {gold_in_top5}")
    print(f"  Raw model output: {raw}")
    print(f"  Parsed answer: {parsed_answer}")
    print(f"  Cited chunk IDs: {cited_sources}")
    print(f"  Status: {status}")
    print(f"  Citation flags: {citation_info}")
    print(f"  Answer-correct flag: {is_correct}")
    print(f"  Latency: {latency:.2f}s")
    print(f"  prompt_eval_count: {prompt_eval_count}")
    print(f"  eval_count: {eval_count}")
    print("\n")

if __name__ == "__main__":
    run_smoke_test()