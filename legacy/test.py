import requests

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5:1.5b"


# # /api/generate
# generate_response = requests.post(
#     f"{OLLAMA_URL}/api/generate",
#     json={
#         "model": MODEL,
#         "prompt": "Explain LLMs in simple words.",
#         "stream": False
#     }
# )

# print("\n========== /api/generate ==========")
# print(generate_response.json())


# /api/chat
chat_response = requests.post(
    f"{OLLAMA_URL}/api/chat",
    json={
        "model": MODEL,
        "message": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Give me a JSON object with a person's name, age, and city."}
        ],
        "stream": True
    }
)

print("\n========== /api/chat ==========")
print(chat_response.json())