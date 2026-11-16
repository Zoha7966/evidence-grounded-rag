# Evidence-Grounded RAG: Static vs Agentic Retrieval over Scientific Documents

Status: work in progress. No results have been produced yet.

## Research question
Does an agentic retrieval loop (grade evidence, rewrite query, retry, abstain) improve
accuracy, faithfulness and abstention over naive and enhanced (hybrid + rerank) RAG, and at what cost
(tokens, calls, latency)? Compared with a small local model and a larger hosted model.

## Systems
1. Naive RAG (dense retrieval)
2. Enhanced RAG (BM25 + dense, reranking)
3. Agentic RAG (LangGraph loop)

## Metrics
Recall@K, Precision@K, MRR, answer correctness, citation correctness, faithfulness, abstention accuracy, cost.

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
pytest
```

## Layout
configs/ experiment settings | data/eval/ labeled questions | src/rag/ code | tests/ | results/ | report/ | docs/EXPERIMENT_LOG.md
