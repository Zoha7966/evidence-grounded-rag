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
TOP_K = 10

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:1.5b"

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_QUOTA_BLOCKED = False

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = None


# =========================================================
# 2. RESPONSE SCHEMA
# =========================================================

class ResearchAnswer(BaseModel):
    answer: str = Field(
        description=(
            "Answer using only the retrieved excerpts. "
            "If evidence is insufficient, say so."
        )
    )

    sources: list[str] = Field(
        description=(
            "Exact chunk IDs that support the answer. "
            "Use only IDs supplied in the context."
        )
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

def chunk_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """Split text into overlapping word-based chunks."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Invalid chunk size or overlap."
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
    """Create a fingerprint of the PDF and chunk settings."""

    path = Path(PDF_PATH)
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    digest.update(
        f"{CHUNK_SIZE}:{CHUNK_OVERLAP}".encode()
    )

    return digest.hexdigest()


def prepare_collection():
    """
    Reuse the existing collection if the PDF and chunk settings
    match. Otherwise, rebuild it.
    """

    global collection

    if not Path(PDF_PATH).exists():
        raise FileNotFoundError(
            f"PDF not found: {Path(PDF_PATH).resolve()}"
        )

    fingerprint = get_pdf_fingerprint()

    try:
        existing = client.get_collection(COLLECTION_NAME)
    except Exception:
        existing = None

    if existing is not None:
        metadata = existing.metadata or {}

        if metadata.get("pdf_fingerprint") == fingerprint:
            collection = existing

            print(
                f"Using existing collection: "
                f"{collection.count()} chunks"
            )
            return

        print("PDF/settings changed or fingerprint missing.")
        print("Rebuilding the Chroma collection...")

        client.delete_collection(COLLECTION_NAME)

    full_text = read_pdf(PDF_PATH)
    chunks = chunk_text(full_text)

    if not chunks:
        raise ValueError(
            "No chunks were created from the PDF."
        )

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "pdf_fingerprint": fingerprint,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "hnsw:space": "cosine",
        },
    )

    ids = [
        f"chunk_{i:04d}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "chunk_index": i,
            "word_count": len(chunk.split()),
        }
        for i, chunk in enumerate(chunks)
    ]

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
    """Retrieve the top-K most similar chunks."""

    if collection is None:
        raise RuntimeError(
            "Collection not initialized. "
            "Call prepare_collection() first."
        )

    total = collection.count()

    if total == 0:
        return []

    result = collection.query(
        query_texts=[question],
        n_results=min(top_k, total),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    retrieved = []

    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    for chunk_id, document, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
    ):
        retrieved.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata or {},
            "distance": float(distance),
        })

    return retrieved


def print_retrieved_chunks(chunks):
    """Print the chunks retrieved for a question."""

    for rank, chunk in enumerate(chunks, start=1):
        print(
            f"\nRank {rank} | ID: {chunk['id']} | "
            f"Distance: {chunk['distance']:.4f}"
        )
        print(chunk["text"][:700])


# =========================================================
# 7. PARSE AND VALIDATE MODEL OUTPUT
# =========================================================

def parse_answer(raw_text):
    """Parse model JSON into the response schema."""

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
    Check whether cited chunk IDs were actually retrieved.
    This checks citation validity, not factual correctness.
    """

    allowed_ids = {
        chunk["id"]
        for chunk in retrieved_chunks
    }

    valid_sources = [
        source
        for source in answer_object.sources
        if source in allowed_ids
    ]

    if not valid_sources:
        print(
            "No valid source IDs returned. "
            "Using abstention."
        )

        return ResearchAnswer(
            answer=ABSTENTION,
            sources=[],
        )

    answer_object.sources = list(
        dict.fromkeys(valid_sources)
    )

    return answer_object


# =========================================================
# 8. PROMPT BUILDER
# =========================================================

def build_prompt(question, retrieved_chunks):
    """Build an evidence-only prompt for both models."""

    context_parts = []

    for chunk in retrieved_chunks:
        context_parts.append(
            f"CHUNK ID: {chunk['id']}\n"
            f"TEXT: {chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    return f"""
You are a careful research assistant answering questions
about a research paper.

RULES:
1. Answer using ONLY the supplied excerpts.
2. Do not use outside knowledge or guess.
3. If the excerpts do not contain enough evidence to answer,
   use exactly this answer:
   "{ABSTENTION}"
   and return an empty sources list.
4. Do not answer from your general knowledge.
5. Cite only exact CHUNK IDs shown in the context.
6. Include only chunks that directly support your answer.
7. Return valid JSON with exactly these fields:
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
    """Call Qwen through Ollama's chat API."""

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
                    "Follow the evidence-only instructions. "
                    "Return only JSON matching the schema. "
                    "Do not use outside knowledge."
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

        raw_text = data.get(
            "message", {}
        ).get("content", "")

        if not raw_text:
            print("Qwen returned empty content.")

            return ResearchAnswer(
                answer=ABSTENTION,
                sources=[],
            )

        parsed = parse_answer(raw_text)

        return validate_answer(
            parsed,
            retrieved_chunks,
        )

    except requests.exceptions.ConnectionError:
        print(
            "Qwen error: Ollama is not running. "
            "Start Ollama and check the model."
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
    """Call Gemini with structured output and limited retries."""

    global GEMINI_QUOTA_BLOCKED

    if GEMINI_QUOTA_BLOCKED:
        print(
            "Gemini skipped: quota was already exhausted."
        )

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
        print(
            "Gemini skipped: GEMINI_API_KEY is not set."
        )

        return ResearchAnswer(
            answer="Gemini skipped: API key is not configured.",
            sources=[],
        )

    try:
        gemini_client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(
                timeout=60000
            ),
        )

        prompt = build_prompt(
            question,
            retrieved_chunks,
        )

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

                return validate_answer(
                    parsed,
                    retrieved_chunks,
                )

            except ServerError as error:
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
                        "Skipping further Gemini calls."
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
# 11. ONLY TWO UNANSWERABLE QUESTIONS
# =========================================================

questions = [
    "How many parameters does GPT-4 have?",
    "How many layers does BERT have?",
]


# =========================================================
# 12. RESULT PRINTING
# =========================================================

def print_model_summary(model_name, answer_object):
    print(f"\n{model_name} ANSWER:")
    print(answer_object.answer)
    print(f"Sources: {answer_object.sources}")


# =========================================================
# 13. MAIN
# =========================================================

def main():
    print("=" * 65)
    print("RAG — UNANSWERABLE QUESTIONS EXPERIMENT")
    print("=" * 65)

    print(f"Configured TOP_K: {TOP_K}")
    print(f"Qwen model: {OLLAMA_MODEL}")
    print(f"Gemini model: {GEMINI_MODEL}")

    prepare_collection()

    print(f"Total chunks in collection: {collection.count()}")

    for index, question in enumerate(questions, start=1):
        print("\n" + "=" * 65)
        print(f"QUESTION {index}: {question}")
        print("=" * 65)

        chunks = retrieve_chunks(
            question,
            top_k=TOP_K,
        )

        print(f"\nChunks retrieved: {len(chunks)}")
        print("\nRetrieved evidence:")
        print_retrieved_chunks(chunks)

        print("\nCalling Qwen...")
        qwen_result = call_qwen(
            question,
            chunks,
        )
        print_model_summary(
            "QWEN",
            qwen_result,
        )

        print("\nCalling Gemini...")
        gemini_result = call_gemini(
            question,
            chunks,
        )
        print_model_summary(
            "GEMINI",
            gemini_result,
        )

    print("\n" + "=" * 65)
    print("EXPERIMENT FINISHED")
    print("=" * 65)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print(
            f"\nPipeline failed: "
            f"{type(error).__name__}: {error}"
        )