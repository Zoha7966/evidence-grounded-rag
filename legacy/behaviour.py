import requests
import json

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5:1.5b"

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "city": {"type": "string"}
    },
    "required": ["name", "age", "city"]
}

prompts = [
    "Give me a JSON object for Alice, age 25, who lives in London.",
    "Create a person named Ahmed who is 30 years old and lives in Lahore.",
    "Return information about Sarah, age 22, from Toronto.",
    "Give me a person called John, aged 41, living in New York.",
    "Create a JSON record for Maria, 28, from Madrid."
]

for i, prompt in enumerate(prompts, 1):

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "format": schema,
            "stream": False
        }
    )

    raw = response.json()

    content = raw["message"]["content"]

    print(f"\n{'=' * 60}")
    print(f"TEST {i}")
    print(f"{'=' * 60}")

    print("RAW CONTENT:")
    print(content)

    parsed = json.loads(content)

    print("\nPARSED:")
    print(parsed)

    print("\nTYPES:")
    print("name:", type(parsed["name"]).__name__)
    print("age :", type(parsed["age"]).__name__)
    print("city:", type(parsed["city"]).__name__)