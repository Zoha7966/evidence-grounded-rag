# Recovery Report - Evidence-Grounded RAG

**Date:** 2026-11-16
**Status:** Recovery Phase 1 Complete

## 1. Confirmed (Verified Files & Logic)
- **PDF Loading:** `pypdf` (PdfReader) is used consistently across `rag.py` and `g_in_rag_*.py`.
- **Chunking Strategy:** Word-based overlapping chunks (Fixed size).
  - Baseline: 300 words, 50 overlap.
  - Optimized: 120 words, 20 overlap (used in evaluation scripts).
- **Vector Store:** ChromaDB (PersistentClient) at `./chroma_rag`.
- **Baseline Retrieval:** Dense retrieval (Cosine similarity) via Chroma's default embedding model (`all-MiniLM-L6-v2`).
- **Generation Logic:** 
  - Qwen 2.5 (1.5b) via Ollama.
  - Gemini 1.5 Flash (via `google-genai` SDK).
- **Evaluation Framework:** `Recall@K`, `Precision@K`, `Hit@K`, and `MRR` implemented in `src/rag/metrics.py`.

## 2. Partial (Needs Refactoring/Connection)
- **Baseline Config:** `configs/baseline.yaml` exists but has placeholders (e.g., `TODO_fill_exact_model_name`).
- **Integration:** The project structure in `evidence-grounded-rag/` is set up but legacy scripts are not yet modularized into `src/`.
- **Data:** `Attention_is_all_you_need` (PDF) exists in parent directory but should be moved/linked to `data/raw/` as per config.

## 3. Planned (Next Steps)
- **Modularization:** Move logic from `legacy/` into `src/rag/` (loader, chunker, vector_store, generator).
- **Environment Setup:** Create a unified `.env` for the new repo.
- **Reranking:** `Enhanced RAG` (BM25 + Rerank) logic is described in README but not fully implemented in legacy scripts.
- **Agentic Loop:** LangGraph orchestration for Agentic RAG.

## 4. Unknown (Risks & Gaps)
- **Ollama Models:** Confirmed `qwen2.5:1.5b` is used, but not verified if it's currently pulled/running on the host.
- **Chroma Persistence:** `chroma_rag` folder exists, but the consistency of the index across different scripts needs verification (some scripts use `attention_paper`, others `attention_paper_small`).
- **Embedding Match:** While both use Chroma defaults, explicit model definition is missing in `baseline.yaml`.

---
**Note:** `git status` shows untracked files. No commits made yet.
