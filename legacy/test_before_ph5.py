import argparse
import json
import logging
import os
import time
from typing import Literal

import chromadb
import requests
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel


# ============================================================
# CONFIG
# ============================================================

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:1.5b"

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "news_articles"

TOP_K = 3
MAX_RETRIES = 3

# IMPORTANT:
# If True, Ollama is considered successful ONLY if it actually
# makes the get_article_metadata tool call.
#
# This prevents us from claiming that tool calling was verified
# when the model simply answered without using the tool.
REQUIRE_OLLAMA_TOOL_CALL = True


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("hybrid_research")
logger.setLevel(logging.INFO)

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

file_handler = logging.FileHandler(
    "hybrid_research.log",
    encoding="utf-8"
)
file_handler.setFormatter(formatter)

# Prevent duplicate handlers if this module is imported/reloaded.
if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# ============================================================
# OUTPUT SCHEMA
# ============================================================

class ResearchAnswer(BaseModel):
    answer: str
    sources: list[str]
    confidence: Literal["low", "medium", "high"]


# ============================================================
# CHROMA
# ============================================================

# Reuse one persistent client instead of reconnecting on every
# function call.
chroma_client = chromadb.PersistentClient(
    path=CHROMA_PATH
)


def get_collection():
    return chroma_client.get_collection(
        name=COLLECTION_NAME
    )


def retrieve_articles(
    question: str,
    top_k: int = TOP_K
):
    collection = get_collection()

    results = collection.query(
        query_texts=[question],
        n_results=top_k
    )

    ids = results["ids"][0]
    documents = results["documents"][0]
    distances = results["distances"][0]

    articles = []

    for article_id, title, distance in zip(
        ids,
        documents,
        distances
    ):
        articles.append(
            {
                "id": article_id,
                "title": title,
                "distance": distance
            }
        )

    return articles


# ============================================================
# REAL TOOL
# ============================================================

def get_article_metadata(article_id: str) -> dict:
    """
    Return metadata for a retrieved article.
    """

    collection = get_collection()

    result = collection.get(
        ids=[article_id],
        include=["documents", "metadatas"]
    )

    if not result["ids"]:
        return {
            "error": f"Article {article_id} was not found."
        }

    return {
        "id": result["ids"][0],
        "title": result["documents"][0],
        "metadata": result["metadatas"][0]
    }


# ============================================================
# PROMPT
# ============================================================

def build_prompt(
    question: str,
    articles: list[dict]
) -> str:

    context_parts = []

    for article in articles:
        context_parts.append(
            f"""
ARTICLE ID: {article["id"]}
TITLE: {article["title"]}
RETRIEVAL DISTANCE: {article["distance"]}
"""
        )

    context = "\n".join(context_parts)

    return f"""
You are a grounded research assistant.

Answer the user's question ONLY using the provided articles.

Do NOT use outside knowledge.
Do NOT invent facts.
Do NOT fill missing information from your own knowledge.

IMPORTANT TOOL REQUIREMENT:

Before producing your final answer, you MUST call
get_article_metadata for at least one article that you intend
to use as a source.

The tool call must use one of the ARTICLE IDs provided below.

Confidence rules:

- high:
  The provided articles directly contain enough evidence to answer.

- medium:
  The articles contain relevant evidence but the answer is incomplete.

- low:
  The articles are weakly related or do not contain enough evidence.

The sources field must contain ONLY the titles of articles that
actually support the answer.

USER QUESTION:
{question}

PROVIDED ARTICLES:
{context}

First verify at least one source using the tool.

Then return the final answer using the required JSON schema.
"""


# ============================================================
# OLLAMA
# ============================================================

def call_ollama(
    question: str,
    articles: list[dict]
):

    logger.info(
        "Trying Ollama model: %s",
        OLLAMA_MODEL
    )

    tool_definition = {
        "type": "function",
        "function": {
            "name": "get_article_metadata",
            "description": (
                "Retrieve metadata for one of the provided article IDs. "
                "You MUST use this tool before answering."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "article_id": {
                        "type": "string",
                        "description": (
                            "ID of one of the provided articles."
                        )
                    }
                },
                "required": ["article_id"]
            }
        }
    }

    messages = [
        {
            "role": "system",
            "content": (
                "You are a grounded research assistant. "
                "Use only the provided articles. "
                "You MUST call get_article_metadata for at least "
                "one provided article before answering."
            )
        },
        {
            "role": "user",
            "content": build_prompt(
                question,
                articles
            )
        }
    ]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "tools": [tool_definition]
    }

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json=payload,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    assistant_message = data.get(
        "message",
        {}
    )

    tool_calls = assistant_message.get(
        "tool_calls",
        []
    )

    # --------------------------------------------------------
    # VERIFY REAL TOOL CALL
    # --------------------------------------------------------

    if not tool_calls:

        logger.warning(
            "Ollama returned NO tool call."
        )

        if REQUIRE_OLLAMA_TOOL_CALL:

            raise RuntimeError(
                "Ollama answered without calling "
                "get_article_metadata. "
                "Tool-calling verification failed."
            )

    tool_call_executed = False

    # --------------------------------------------------------
    # EXECUTE REAL TOOL CALL(S)
    # --------------------------------------------------------

    for tool_call in tool_calls:

        function = tool_call.get(
            "function",
            {}
        )

        function_name = function.get(
            "name"
        )

        if function_name != "get_article_metadata":
            logger.warning(
                "Ignoring unknown tool: %s",
                function_name
            )
            continue

        arguments = function.get(
            "arguments",
            {}
        )

        # Some Ollama/model combinations may return arguments
        # as a JSON string rather than a dictionary.
        if isinstance(arguments, str):

            arguments = json.loads(arguments)

        article_id = arguments.get(
            "article_id"
        )

        if not article_id:
            raise RuntimeError(
                "Tool call did not provide article_id."
            )

        logger.info(
            "Ollama requested tool call: "
            "get_article_metadata(%s)",
            article_id
        )

        tool_result = get_article_metadata(
            article_id
        )

        logger.info(
            "Tool executed successfully for article %s.",
            article_id
        )

        tool_call_executed = True

        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [tool_call]
            }
        )

        messages.append(
            {
                "role": "tool",
                "content": json.dumps(
                    tool_result,
                    ensure_ascii=False
                )
            }
        )

    if REQUIRE_OLLAMA_TOOL_CALL and not tool_call_executed:

        raise RuntimeError(
            "Ollama produced tool_calls, but none were "
            "a valid get_article_metadata call."
        )

    # --------------------------------------------------------
    # FINAL STRUCTURED RESPONSE
    # --------------------------------------------------------

    schema = ResearchAnswer.model_json_schema()

    final_payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "format": schema
    }

    final_response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json=final_payload,
        timeout=60
    )

    final_response.raise_for_status()

    final_data = final_response.json()

    text = final_data["message"]["content"]

    result = ResearchAnswer.model_validate_json(
        text
    )

    logger.info(
        "Ollama successfully answered "
        "AFTER a verified tool call."
    )

    return result, "ollama"


# ============================================================
# GEMINI
# ============================================================

def call_gemini(
    question: str,
    articles: list[dict]
):

    logger.info(
        "Falling back to Gemini model: %s",
        GEMINI_MODEL
    )

    client = genai.Client()

    def metadata_tool(article_id: str) -> dict:
        """
        Returns metadata for a retrieved article ID.

        Args:
            article_id: ID of the article to inspect.

        Returns:
            Article metadata.
        """

        logger.info(
            "Gemini requested tool call: "
            "get_article_metadata(%s)",
            article_id
        )

        return get_article_metadata(
            article_id
        )

    prompt = build_prompt(
        question,
        articles
    )

    for attempt in range(MAX_RETRIES):

        try:

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={
                    "system_instruction": (
                        "Answer ONLY from the provided articles. "
                        "Do not use outside knowledge. "
                        "Before answering, use "
                        "get_article_metadata for at least one "
                        "provided article."
                    ),
                    "response_mime_type": "application/json",
                    "response_schema": ResearchAnswer,
                    "tools": [metadata_tool]
                }
            )

            if not response.text:

                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            result = ResearchAnswer.model_validate_json(
                response.text
            )

            logger.info(
                "Gemini successfully answered."
            )

            return result, "gemini"

        # ----------------------------------------------------
        # ONLY RETRY SERVER-SIDE API ERRORS
        # ----------------------------------------------------

        except genai_errors.ServerError as e:

            logger.warning(
                "Gemini server error on attempt %d/%d: %s",
                attempt + 1,
                MAX_RETRIES,
                e
            )

            if attempt == MAX_RETRIES - 1:

                raise

            wait_time = 2 ** attempt

            logger.info(
                "Retrying Gemini in %d seconds...",
                wait_time
            )

            time.sleep(wait_time)

        # ----------------------------------------------------
        # DO NOT RETRY VALIDATION / AUTH / PROGRAMMING ERRORS
        # ----------------------------------------------------

        except Exception as e:

            logger.error(
                "Gemini non-retryable error: %s",
                e
            )

            raise


# ============================================================
# MAIN HYBRID PIPELINE
# ============================================================

def run(question: str):

    logger.info(
        "Starting research assistant for question: %s",
        question
    )

    # --------------------------------------------------------
    # RETRIEVAL
    # --------------------------------------------------------

    try:

        articles = retrieve_articles(
            question
        )

    except Exception as e:

        logger.exception(
            "Chroma retrieval failed."
        )

        return {
            "error": "Retrieval failed.",
            "details": str(e)
        }

    logger.info(
        "Retrieved %d articles.",
        len(articles)
    )

    for article in articles:

        logger.info(
            "Retrieved article %s: %s",
            article["id"],
            article["title"]
        )

    # --------------------------------------------------------
    # OLLAMA FIRST
    # --------------------------------------------------------

    try:

        result, provider = call_ollama(
            question,
            articles
        )

        output = result.model_dump()

        output["provider"] = provider

        return output

    except Exception as e:

        logger.warning(
            "Ollama failed or tool verification failed: %s",
            e
        )

    # --------------------------------------------------------
    # GEMINI FALLBACK
    # --------------------------------------------------------

    try:

        result, provider = call_gemini(
            question,
            articles
        )

        output = result.model_dump()

        output["provider"] = provider

        return output

    except Exception as e:

        logger.exception(
            "Both Ollama and Gemini failed."
        )

        return {
            "error": "Both LLM providers failed.",
            "details": str(e)
        }


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Hybrid Research Assistant"
    )

    parser.add_argument(
        "question",
        type=str,
        help="Research question to answer."
    )

    args = parser.parse_args()

    result = run(
        args.question
    )

    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
