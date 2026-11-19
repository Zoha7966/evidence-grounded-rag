import requests
import json

OLLAMA_URL = "http://localhost:11434"

response = requests.post(
    f"{OLLAMA_URL}/api/chat",
    json={
        "model": "qwen2.5:1.5b",
        "messages": [
            {
                "role": "user",
                "content": "Give me names of 2 of types of cats."
            }
        ],
        "stream": True
    },
    stream=True,
    timeout=1
)

full_text = ""
print("STATUS CODE:", response.status_code)   # add before the for loop

for line in response.iter_lines():

    if line:
        chunk = json.loads(line)
        print("MODEL USED:", chunk.get("model"))   # add inside the loop, first thing

        if "error" in chunk:
            print("OLLAMA ERROR:", chunk["error"])
            break

        text = chunk["message"]["content"]

        print(text, end="", flush=True)

        full_text += text

print("\n\n--- COMPLETE TEXT ---")
print(full_text)