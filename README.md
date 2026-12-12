# Evidence-grounded QA over scientific papers: retrieval, faithfulness and abstention

A small, reproducible empirical study. It asks how three retrievers (BM25, dense, hybrid) compare on four scientific papers, how often a small local model answers correctly from the retrieved chunks, and whether it abstains when the evidence is missing.

This is a student project, not a publication, and it makes no claim of novelty. The sample is small (28 answerable and 20 unanswerable questions, four papers, one 1.5B model, one grader), so differences of one or two questions should not be read as rankings.

## Main results

All numbers below are read from files in `results/`; `python src/rag/make_report_assets.py` regenerates them as `results/summary_table.md` and the figures in `results/figures/`.

| Measure | BM25 | Dense | Hybrid |
|---|---|---|---|
| Hit@5, 28 answerable questions (chunk 120, overlap 20, question prefix removed) | 23/28 | 19/28 | 23/28 |
| Hit@5, question prefix kept (ablation) | 23/28 | 17/28 | 22/28 |
| Answer correct by manual grading, 28 answerable | 23/28 (1 partial, 4 wrong) | not generated | 25/28 (0 partial, 3 wrong) |
| Answer correct by rule-based proxy v4 | 18/28 | not generated | 19/28 |
| Correct abstention, 8 original unanswerable questions | 4/8 | not generated | 3/8 |
| Correct abstention, 12 new unanswerable questions | 5/12 | not generated | 5/12 |

Generation used Qwen2.5 1.5B through Ollama (temperature 0, seed 42, `num_ctx` 4096, top-5 chunks) and the question prefix removed ("In the <paper>, ..."). The difference between BM25 (23/28) and hybrid (25/28) is two questions and is not evidence that one is better. Abstention is the weakest part of the system.

## Data

Four papers (arXiv IDs): Attention Is All You Need (1706.03762), ResNet (1512.03385), CAMELS (2010.00619) and a RAG survey (2405.06211). The PDFs and the cleaned text in `data/processed/` are **not** in this repository; download the PDFs from arXiv and extract the text yourself.

Questions are in `data/eval/`:

* `questions.jsonl`: 36 questions, 28 answerable (each with an expected answer, the exact evidence sentence and a page, validated by me) and 8 unanswerable (checked by keyword search only).
* `unanswerable_new.jsonl`: 12 further unanswerable questions, written and frozen before they were run on any retriever. `unanswerable_candidates.jsonl` holds the 16 drafts they were chosen from.

Most questions were drafted with LLM assistance and checked by me.

## Setup

```powershell
python -m venv .venv            # I used Python 3.14
.venv\Scripts\Activate.ps1
pip install -r results\environment.txt
ollama pull qwen2.5:1.5b
```

`results/environment.txt` is the `pip freeze` of the environment used. Dense retrieval uses ChromaDB's default embedding function (`[CHECK in src/rag/eval_retrieval.py and name the model]`). Run all commands from the repository root.

## Reproducing the results

The commands below follow the scripts' `--help`. Output names follow the existing files in `results/`. I ran the original experiments with these scripts; I have not re-run this exact list from a clean clone.

```powershell
# 1. Retrieval (hit@5 and related metrics)
python src/rag/eval_retrieval.py --method bm25 --chunk-size 120 --overlap 20 --strip-prefix --name bm25_c120_o20_noprefix
python src/rag/eval_retrieval.py --method dense --chunk-size 120 --overlap 20 --strip-prefix --name dense_c120_o20_noprefix
python src/rag/eval_retrieval.py --method hybrid --chunk-size 120 --overlap 20 --strip-prefix --name hybrid_c120_o20_noprefix

# 2. Generation on the 36 original questions (needs Ollama running)
python src/rag/generation.py --retriever bm25 --out-name gen_bm25_rerun
python src/rag/generation.py --retriever hybrid --out-name gen_hybrid_rerun

# 3. Generation on the 12 new unanswerable questions
python src/rag/generation.py --retriever bm25 --questions data/eval/unanswerable_new.jsonl --out-name new_unans_bm25
python src/rag/generation.py --retriever hybrid --questions data/eval/unanswerable_new.jsonl --out-name new_unans_hybrid

# 4. Scoring and summaries
python src/rag/rescore_v4.py
python src/rag/hybrid_grading_diff.py
python src/rag/hybrid_manual_summary.py
python src/rag/new_unans_summary.py
python src/rag/make_report_assets.py

# 5. Tests (one test needs the paper text in data/processed and is skipped without it)
python -m pytest -q
```

`generation.py` refuses to overwrite an existing output file unless `--force` is passed, and it also writes `<name>_summary.json` and `<name>_manual_grading.csv`; never use `--force` with a name that holds manual grades.

## Grading

* **Manual grading is the primary measure.** For answerable questions a correct answer matches the expected answer (formatting differences count as correct); for unanswerable questions the only correct behavior is to abstain. A paraphrased abstention counts as an abstention (one case, `new_010`, hybrid; the automatic detector marked it answered).
* BM25: all 36 answers were graded by me. Hybrid: I graded only the 13 answers that differed from BM25 (in text or status); the other 23 inherit the BM25 grade.
* The grader is one person and was not blind to the retriever.
* The rule-based proxy (`src/rag/scoring.py`) is a secondary check. Three defects were found and fixed test-first: a percent boundary bug, a boundary defect in which "8" matched inside "1.8", and numeric comparison that ignored decimal points and signs. The proxy undercounts relative to manual grading (BM25: 18/28 against 23/28).

## Repository layout

```
src/rag/    chunking, retrieval evaluation, generation, scoring, rescoring, summaries
tests/      pytest tests (all pass at the time of writing)
data/eval/  question files (no paper text)
results/    raw outputs, manual grading CSVs, summaries, figures
legacy/     early helper scripts
```

## Limitations

* 28 answerable and 20 unanswerable questions over four papers; one 1.5B model; one grader.
* The gold passage is one chunk (at least half of the evidence sentence's words), which is strict.
* The 8 original unanswerable questions were checked by keyword search only and were inspected before the main results were final; the 12 new ones were frozen before testing. Keyword search shows that a term is absent, not that no passage answers the question.
* Many unanswerable questions are about details clearly outside the papers (hardware, people, buildings), so they are probably easier than questions closer to a paper's content.
* The abstention detector looks for fixed phrases and misses paraphrased abstentions.
* No evidence-sufficiency check and no agentic loop were implemented or tested.
* The results describe this setup only and do not generalize to other models, domains or corpus sizes.

## What is verified and what is not

Verified from files: every number in the results table, the chunk-id match showing that generation used the prefix-removed retrieval (28/28 questions for hybrid), and the test suite. Not verified here: the exact dense embedding model (see Setup) and a from-scratch run of the reproduction list above on a clean clone.
