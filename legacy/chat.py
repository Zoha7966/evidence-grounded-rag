
import argparse
import json
import logging
import requests


# ==========================================
# Configuration
# ==========================================

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:1.5b"


# ==========================================
# Logging Configuration
# ==========================================

def setup_logging():
    logger = logging.getLogger()

    logger.setLevel(logging.INFO)

    # Prevent duplicate handlers if setup_logging()
    # is called more than once.
    if logger.handlers:
        return

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    # Log to file
    file_handler = logging.FileHandler(
        "chat.log",
        encoding="utf-8"
    )

    # Log to console
    console_handler = logging.StreamHandler()

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


# ==========================================
# Ollama API Function
# ==========================================

def ask(messages, model=DEFAULT_MODEL, timeout=30):
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True
            },
            stream=True,
            timeout=timeout
        )

    except requests.exceptions.ReadTimeout:
        return None, "Request timed out"

    except requests.exceptions.ConnectionError:
        return None, "Ollama isn't running"

    except requests.exceptions.RequestException as error:
        return None, f"Request failed: {error}"

    # Handle HTTP-level errors
    if response.status_code != 200:
        try:
            error_data = response.json()
            error_message = error_data.get(
                "error",
                "Unknown Ollama error"
            )

        except ValueError:
            error_message = "Unknown server error"

        return None, error_message

    full_text = ""

    try:
        for line in response.iter_lines():

            if not line:
                continue

            chunk = json.loads(line)

            # Handle errors inside streaming chunks
            if "error" in chunk:
                return None, chunk["error"]

            text = chunk["message"]["content"]

            print(text, end="", flush=True)
            full_text += text

    except requests.exceptions.RequestException as error:
        return None, f"Streaming failed: {error}"

    print()  # Move to the next line after streaming

    return full_text, None


# ==========================================
# Main CLI Application
# ==========================================

def main():

    setup_logging()

    parser = argparse.ArgumentParser(
        description="Chat with a local Ollama model"
    )

    parser.add_argument(
        "prompt",
        help="Your question or instruction"
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Which Ollama model to use"
    )

    args = parser.parse_args()

    prompt = args.prompt
    model = args.model

    logging.info("Model selected: %s", model)
    logging.info("Prompt length: %d characters", len(prompt))

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    logging.info("Sending request to Ollama")

    full_text, error = ask(
        messages=messages,
        model=model
    )

    if error is not None:
        logging.error("Request failed: %s", error)
        print(f"\nError: {error}")

    else:
        logging.info(
            "Request successful. Response length: %d characters",
            len(full_text)
        )


if __name__ == "__main__":
    main()