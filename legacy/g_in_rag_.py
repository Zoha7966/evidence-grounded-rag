import os
import re
import json
import time
import hashlib
from pathlib import Path

import chromadb
import requests
from pydantic import BaseModel, Field
from pypdf import PdfReader
from google import genai
from google.genai import types
from google.genai.errors import ServerError


# =========================================================
# 1. CONFIGURATION
# =========================================================

PDF_PATH = "Attention_is_all_you_need"

CHROMA_PATH = "./chroma_rag"
COLLECTION_NAME = "attention_paper_small"

CHUNK_SIZE = 120
CHUNK_OVERLAP = 20
TOP_K = 5

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:1.5b"

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Avoid repeated API calls after a quota error.
GEMINI_QUOTA_BLOCKED = False

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = None


# =========================================================
# 2. OUTPUT SCHEMA
# =========================================================

class ResearchAnswer(BaseModel):
    answer: str = Field(
        description="Answer using only the retrieved excerpts. "
                    "If evidence is insufficient, say so."
    )
    sources: list[str] = Field(
        description="Exact chunk IDs that support the answer. "
                    "Use only IDs supplied in the context."
    )


ABSTENTION = "Not found in the retrieved excerpts."


# =========================================================
# 3. PDF READING
# =========================================================

def read_pdf(pdf_path):
    """Extract text from every page of the PDF."""

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found: {path.resolve()}\n"
            "Check PDF_PATH at the top of the script."
        )

    reader = PdfReader(str(path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        # Normalize whitespace while preserving page boundaries.
        text = re.sub(r"\s+", " ", text).strip()

        if text:
            pages.append(
                f"[PDF page {page_number}] {text}"
            )

    full_text = "\n".join(pages)

    if not full_text.strip():
        raise ValueError(
            "No text extracted from the PDF. "
            "The PDF may be scanned and require OCR."
        )

    print(f"PDF pages: {len(reader.pages)}")
    print(f"Extracted characters: {len(full_text)}")

    return full_text


# =========================================================
# 4. TEXT CHUNKING
# =========================================================

def chunk_text(text, chunk_size=CHUNK_SIZE,
               overlap=CHUNK_OVERLAP):
    """Split text into overlapping word-based chunks."""

    if overlap >= chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
        )

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if start + chunk_size >= len(words):
            break

    return chunks


# =========================================================
# 5. CHROMA COLLECTION PREPARATION
# =========================================================

def get_pdf_fingerprint():
    """Fingerprint the PDF and chunk settings."""

    path = Path(PDF_PATH)

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    digest.update(
        f"{CHUNK_SIZE}:{CHUNK_OVERLAP}".encode()
    )

    return digest.hexdigest()


def prepare_collection():
    """
    Rebuild the collection if the PDF or chunk settings changed.
    This prevents old chunks from silently remaining in the database.
    """

    global collection

    if not Path(PDF_PATH).exists():
        raise FileNotFoundError(
            f"PDF not found: {Path(PDF_PATH).resolve()}"
        )

    fingerprint = get_pdf_fingerprint()

    existing = None

    try:
        existing = client.get_collection(COLLECTION_NAME)
    except Exception:
        existing = None

    if existing is not None:
        metadata = existing.metadata or {}
        old_fingerprint = metadata.get("pdf_fingerprint")

        if old_fingerprint == fingerprint:
            collection = existing
            print(
                f"Using existing collection: "
                f"{collection.count()} chunks"
            )
            return

        print("PDF/settings changed or old fingerprint missing.")
        print("Rebuilding the Chroma collection...")

        client.delete_collection(COLLECTION_NAME)

    full_text = read_pdf(PDF_PATH)
    chunks = chunk_text(full_text)

    if not chunks:
        raise ValueError("No chunks were created from the PDF.")

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "pdf_fingerprint": fingerprint,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "hnsw:space": "cosine",
        },
    )

    ids = [f"chunk_{i:04d}" for i in range(len(chunks))]

    metadatas = [
        {
            "chunk_index": i,
            "word_count": len(chunk.split()),
        }
        for i, chunk in enumerate(chunks)
    ]

    # Add in batches to avoid very large requests.
    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        end = start + batch_size

        collection.add(
            ids=ids[start:end],
            documents=chunks[start:end],
            metadatas=metadatas[start:end],
        )

    print(f"Created collection: {COLLECTION_NAME}")
    print(f"Stored chunks: {collection.count()}")


# =========================================================
# 6. RETRIEVAL
# =========================================================

def retrieve_chunks(question, top_k=TOP_K):
    """Retrieve the most similar chunks for a question."""

    if collection is None:
        raise RuntimeError(
            "Collection not initialized. Call prepare_collection() first."
        )

    total = collection.count()

    if total == 0:
        return []

    result = collection.query(
        query_texts=[question],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []

    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    for chunk_id, document, metadata, distance in zip(
        ids, documents, metadatas, distances
    ):
        retrieved.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata or {},
            "distance": float(distance),
        })

    return retrieved


def print_retrieved_chunks(chunks):
    """Print evidence used by the models."""

    for rank, chunk in enumerate(chunks, start=1):
        print(
            f"\nRank {rank} | ID: {chunk['id']} | "
            f"Distance: {chunk['distance']:.4f}"
        )
        print(chunk["text"][:700])


# =========================================================
# 7. NORMALIZE MODEL OUTPUT
# =========================================================

def parse_answer(raw_text):
    """Parse model JSON into the Pydantic schema."""

    try:
        data = json.loads(raw_text)
        return ResearchAnswer.model_validate(data)

    except Exception as error:
        print(f"Output parsing failed: {error}")
        return ResearchAnswer(
            answer=ABSTENTION,
            sources=[],
        )


def validate_answer(answer_object, retrieved_chunks):
    """
    Check whether all cited IDs were actually retrieved.
    This checks citation validity, not full semantic correctness.
    """

    allowed_ids = {
        chunk["id"] for chunk in retrieved_chunks
    }

    valid_sources = [
        source
        for source in answer_object.sources
        if source in allowed_ids
    ]

    if not valid_sources:
        print(
            "GUARD TRIGGERED: No valid source IDs. "
            "Replacing answer with abstention."
        )

        return ResearchAnswer(
            answer=ABSTENTION,
            sources=[],
        )

    answer_object.sources = list(dict.fromkeys(valid_sources))

    return answer_object


# =========================================================
# 8. PROMPT BUILDER
# =========================================================

def build_prompt(question, retrieved_chunks):
    """Build a grounded prompt shared by both models."""

    context_parts = []

    for chunk in retrieved_chunks:
        context_parts.append(
            f"CHUNK ID: {chunk['id']}\n"
            f"TEXT: {chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    return f"""
You are a careful research assistant answering questions about a paper.

RULES:
1. Answer using ONLY the supplied excerpts.
2. Do not use outside knowledge or guess.
3. If the excerpts do not contain enough evidence, use exactly:
   "{ABSTENTION}"
   and return an empty sources list.
4. Cite only exact CHUNK IDs shown in the context.
5. Include only chunks that support your answer.
6. Return valid JSON with exactly these fields:
   "answer": string
   "sources": list of strings

QUESTION:
{question}

RETRIEVED EXCERPTS:
{context}
""".strip()


# =========================================================
# 9. QWEN / OLLAMA
# =========================================================

def call_qwen(question, retrieved_chunks):
    """Call local Qwen through Ollama's chat API."""

    if not retrieved_chunks:
        return ResearchAnswer(
            answer=ABSTENTION,
            sources=[],
        )

    prompt = build_prompt(question, retrieved_chunks)

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Follow the user's evidence-only instructions. "
                    "Return only JSON matching the requested schema."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "format": ResearchAnswer.model_json_schema(),
        "stream": False,
        "options": {
            "temperature": 0,
        },
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=90,
        )

        response.raise_for_status()
        data = response.json()

        raw_text = data.get("message", {}).get("content", "")

        if not raw_text:
            print("Qwen returned empty content.")
            return ResearchAnswer(
                answer=ABSTENTION,
                sources=[],
            )

        parsed = parse_answer(raw_text)
        return validate_answer(parsed, retrieved_chunks)

    except requests.exceptions.ConnectionError:
        print(
            "Qwen error: Ollama is not running. "
            "Start Ollama and ensure the model is installed."
        )

    except requests.exceptions.Timeout:
        print("Qwen error: request timed out.")

    except requests.exceptions.RequestException as error:
        print(f"Qwen HTTP error: {error}")

    except Exception as error:
        print(f"Qwen error: {error}")

    return ResearchAnswer(
        answer=ABSTENTION,
        sources=[],
    )


# =========================================================
# 10. GEMINI
# =========================================================

def call_gemini(question, retrieved_chunks):
    """Call Gemini with structured JSON output and limited retries."""

    global GEMINI_QUOTA_BLOCKED

    if GEMINI_QUOTA_BLOCKED:
        print("Gemini skipped: quota was already exhausted.")
        return ResearchAnswer(
            answer="Gemini skipped because its API quota is exhausted.",
            sources=[],
        )

    if not retrieved_chunks:
        return ResearchAnswer(
            answer=ABSTENTION,
            sources=[],
        )

    if not GEMINI_API_KEY:
        print("Gemini skipped: GEMINI_API_KEY is not set.")
        return ResearchAnswer(
            answer="Gemini skipped: API key is not configured.",
            sources=[],
        )

    try:
        gemini_client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        prompt = build_prompt(question, retrieved_chunks)

        for attempt in range(3):
            try:
                response = gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ResearchAnswer,
                        temperature=0,
                    ),
                )

                raw_text = response.text or ""

                if not raw_text:
                    print("Gemini returned empty content.")
                    return ResearchAnswer(
                        answer=ABSTENTION,
                        sources=[],
                    )

                parsed = parse_answer(raw_text)
                return validate_answer(parsed, retrieved_chunks)

            except ServerError as error:
                # Retry only temporary server errors.
                print(
                    f"Gemini server error "
                    f"(attempt {attempt + 1}/3): {error}"
                )

                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                else:
                    print("Gemini retries exhausted.")

            except Exception as error:
                message = str(error).lower()

                if (
                    "429" in message
                    or "resource_exhausted" in message
                    or "quota" in message
                ):
                    GEMINI_QUOTA_BLOCKED = True
                    print(
                        "Gemini quota exhausted. "
                        "Skipping further Gemini calls this run."
                    )
                else:
                    print(f"Gemini error: {error}")

                break

    except Exception as error:
        print(f"Gemini initialization error: {error}")

    return ResearchAnswer(
        answer=ABSTENTION,
        sources=[],
    )


# =========================================================
# 11. GOLD-RANK EVALUATION
# =========================================================

def normalize_text(text):
    """Normalize whitespace and case for matching."""

    return re.sub(r"\s+", " ", text).strip().lower()


def find_gold_rank(question, gold_variants):
    """
    Return the first rank containing any gold variant.
    Searches only the retrieved top-K chunks.
    """

    if not gold_variants:
        return None

    chunks = retrieve_chunks(question, TOP_K)

    normalized_variants = [
        normalize_text(variant)
        for variant in gold_variants
        if variant.strip()
    ]

    for rank, chunk in enumerate(chunks, start=1):
        normalized_chunk = normalize_text(chunk["text"])

        if any(
            variant in normalized_chunk
            for variant in normalized_variants
        ):
            return rank

    return None


def search_gold_in_full_pdf(gold_variants):
    """
    Diagnostic check: does a gold phrase exist in extracted PDF text?
    This is different from checking whether it is in the top-K retrieval.
    """

    text = normalize_text(read_pdf(PDF_PATH))

    for variant in gold_variants:
        if normalize_text(variant) in text:
            print(f"Found in full extracted PDF: {variant!r}")
            return True

    print("Gold variants not found in extracted PDF text.")
    return False


# =========================================================
# 12. EVALUATION QUESTIONS
# =========================================================

# This experiment compares generation with TOP_K = 5 versus TOP_K = 10.
# Keep these three questions identical across both runs.
questions = [
    "How many attention heads does the base Transformer use?",
    "What is the model dimension d_model in the base Transformer?",
    "What is the inner dimension of the feed-forward network in the base Transformer?",
]

# Gold variants are evidence phrases used to check retrieval.
# They are not supplied to Qwen or Gemini as answers.
evaluation_cases = [
    {
        "question": questions[0],
        "gold_variants": [
            "h = 8",
            "h=8",
            "8 parallel attention layers",
        ],
    },
    {
        "question": questions[1],
        "gold_variants": [
            "d_model = 512",
            "d_model=512",
            "dmodel = 512",
            "dmodel=512",
        ],
    },
    {
        "question": questions[2],
        "gold_variants": [
            "d_ff = 2048",
            "d_ff=2048",
            "dff = 2048",
            "dff=2048",
            "inner-layer has dimensionality d_ff = 2048",
        ],
    },
]


# =========================================================
# 13. RESULT PRINTING
# =========================================================

def print_model_summary(model_name, answer_object):
    print(f"\n{model_name} ANSWER:")
    print(answer_object.answer)
    print(f"Sources: {answer_object.sources}")


# =========================================================
# 14. MAIN
# =========================================================

def main():
    print("=" * 65)
    print("RAG RESEARCH ASSISTANT EVALUATION")
    print("=" * 65)

    prepare_collection()

    # STEP A: Gold-rank evaluation. Run exactly once per question.
    print("\n" + "=" * 65)
    print("STEP A — RETRIEVAL / GOLD-RANK EVALUATION")
    print("=" * 65)

    for case in evaluation_cases:
        question = case["question"]
        variants = case["gold_variants"]

        print(f"\nQuestion: {question}")

        chunks = retrieve_chunks(question, TOP_K)
        print_retrieved_chunks(chunks)

        if not variants:
            print(
                "Gold rank: NOT TESTED "
                "(no gold phrase configured for this question)."
            )
            continue

        rank = find_gold_rank(question, variants)

        print(f"Gold rank in top {TOP_K}: {rank}")

        if rank is None:
            print(
                "Gold phrase was not found in retrieved top-K chunks."
            )

    # STEP B: Inspect whether missing gold evidence is in the PDF.
    print("\n" + "=" * 65)
    print("STEP B — FULL PDF DIAGNOSTIC")
    print("=" * 65)

    search_gold_in_full_pdf([
        "h = 8",
        "h=8",
        "8 parallel attention layers",
    ])

    # STEP C: Model evaluation. Separate from the gold-rank loop.
    print("\n" + "=" * 65)
    print("STEP C — MODEL ANSWER EVALUATION")
    print("=" * 65)

    for index, question in enumerate(questions, start=1):
        print("\n" + "-" * 65)
        print(f"Question {index}: {question}")

        chunks = retrieve_chunks(question, TOP_K)

        print("\nRetrieved evidence:")
        print_retrieved_chunks(chunks)

        print("\nCalling Qwen...")
        qwen_result = call_qwen(question, chunks)
        print_model_summary("QWEN", qwen_result)

        # If Gemini quota was exhausted earlier, call_gemini skips it.
        print("\nCalling Gemini...")
        gemini_result = call_gemini(question, chunks)
        print_model_summary("GEMINI", gemini_result)

    print("\n" + "=" * 65)
    print("EVALUATION FINISHED")
    print("=" * 65)


if __name__ == "__main__":
    main()