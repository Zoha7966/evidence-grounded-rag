import requests
import json


OLLAMA_URL = "http://localhost:11434"


def ask(messages, model="model-donot-exist", timeout=30):

    # 1. Make the request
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


    # 2. Check HTTP status
    if response.status_code != 200:

        try:
            error_data = response.json()
            error_message = error_data.get("error", "Unknown Ollama error")
        except ValueError:
            error_message = "Unknown server error"

        return None, error_message


    # 3. Stream the response
    full_text = ""

    for line in response.iter_lines():

        if not line:
            continue

        chunk = json.loads(line)

        # 4. Check for an Ollama error inside the stream
        if "error" in chunk:
            return None, chunk["error"]

        text = chunk["message"]["content"]

        print(text, end="", flush=True)

        full_text += text


    # 5. Everything succeeded
    return full_text, None


# -------------------------
# Test
# -------------------------

messages = [
    {
        "role": "user",
        "content": "Explain LLMs in simple words."
    }
]

result, error = ask(messages)

print("\n")

if error:
    print("ERROR:", error)
else:
    print("--- COMPLETE TEXT ---")
    print(result)