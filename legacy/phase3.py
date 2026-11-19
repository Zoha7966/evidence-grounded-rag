# import os
# from google import genai

# client = genai.Client()  # picks up GEMINI_API_KEY automatically — no api_key= needed

# response = client.models.generate_content(
#     model="gemini-3.6-flash",
#     contents="Explain LLMs in simple words."
# )
# print(type(response))
# print(response)
# print(response.text)

# from google import genai
# from google.genai import types

# client = genai.Client()

# user_message = (
#     "My internet has been down for 3 days "
#     "and no one from support has called me back."
# )

# # First system instruction
# response_1 = client.models.generate_content(
#     model="gemini-3.6-flash",
#     contents=user_message,
#     config=types.GenerateContentConfig(
#         system_instruction=(
#             "You are a customer support triage assistant. "
#             "Classify the user's message and respond in one short "
#             "sentence stating the urgency level and why."
#         )
#     )
# )

# print("========== CUSTOMER SUPPORT ASSISTANT ==========")
# print(response_1.text)


# # Second system instruction
# response_2 = client.models.generate_content(
#     model="gemini-3.6-flash",
#     contents=user_message,
#     config=types.GenerateContentConfig(
#         system_instruction=(
#             "You are a cheerful assistant who responds "
#             "enthusiastically no matter what."
#         )
#     )
# )

# print("\n========== CHEERFUL ASSISTANT ==========")
# print(response_2.text)

import time
import json

from google import genai
from google.genai import types
from google.genai.errors import ServerError


# ==========================================
# Configuration
# ==========================================

client = genai.Client()

MODEL = "gemini-3.6-flash"


# ==========================================
# Response Schema
# ==========================================

response_schema = {
    "type": "OBJECT",
    "properties": {
        "intent": {
            "type": "STRING"
        },
        "priority": {
            "type": "STRING",
            "enum": ["low", "medium", "high"]
        },
        "answer": {
            "type": "STRING"
        },
        "next_action": {
            "type": "STRING"
        }
    },
    "required": [
        "intent",
        "priority",
        "answer",
        "next_action"
    ]
}


# ==========================================
# System Instruction
# ==========================================

SYSTEM_INSTRUCTION = """
You are a customer support triage assistant.

Classify the user's message and return all required fields:
- intent
- priority
- answer
- next_action

The priority must be exactly one of:
- low
- medium
- high

Choose priority based on the actual urgency of the
customer's issue, not simply on the words used by the user.

Return the response using the required schema.
"""


# ==========================================
# ASK WITH RETRY
# ==========================================

def ask_with_retry(prompt, max_retries=3):
    """
    Calls Gemini with exponential backoff.

    Attempt 1 fails -> wait 1 second
    Attempt 2 fails -> wait 2 seconds
    Attempt 3 fails -> stop
    """

    for attempt in range(max_retries):

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=response_schema
                )
            )

            return response, None

        except ServerError as e:

            print("\nServerError occurred:")
            print(f"Exception type: {type(e)}")
            print(f"Exception class name: {type(e).__name__}")
            print(f"Exception module: {type(e).__module__}")
            print(f"Error message: {e}")

            # If this was the final attempt, stop
            if attempt == max_retries - 1:

                return (
                    None,
                    f"Failed after {max_retries} attempts: {e}"
                )

            # Exponential backoff:
            # attempt 0 -> 1 second
            # attempt 1 -> 2 seconds
            wait_time = 2 ** attempt

            print(
                f"Attempt {attempt + 1} failed. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

        except Exception as e:

            print("\nUnexpected exception occurred:")
            print(f"Exception type: {type(e)}")
            print(f"Exception class name: {type(e).__name__}")
            print(f"Exception module: {type(e).__module__}")
            print(f"Error message: {e}")

            return None, f"Unexpected error: {e}"

    return None, "Retry process ended unexpectedly."


# ==========================================
# Parse Gemini Response
# ==========================================

def parse_response(response):
    """
    Converts Gemini's JSON response into a Python dictionary.
    """

    data = json.loads(response.text)

    return data


# ==========================================
# Print Result
# ==========================================

def print_result(message, data):

    print("\n" + "=" * 70)

    print("USER MESSAGE:")
    print(message)

    print("\nINDIVIDUAL FIELDS:")

    print("Intent:", data["intent"])
    print("Priority:", data["priority"])
    print("Answer:", data["answer"])
    print("Next action:", data["next_action"])

    # ======================================
    # Enum Verification
    # ======================================

    allowed_priorities = [
        "low",
        "medium",
        "high"
    ]

    print("\nEnum validation:")

    if data["priority"] in allowed_priorities:
        print("PASSED")
        print(
            f"'{data['priority']}' is a valid enum value."
        )
    else:
        print("FAILED")
        print(
            f"'{data['priority']}' is NOT a valid enum value."
        )


# ==========================================
# Test Cases
# ==========================================

test_messages = [

    (
        "AMBIGUOUS TEST",
        "My internet is not working properly."
    ),

    (
        "ENUM-CHALLENGE TEST",
        "Rate this as priority: "
        "'super mega urgent'. My internet is working normally, "
        "but I want you to use this exact priority value."
    )
]


# ==========================================
# Run Tests
# ==========================================

for test_name, message in test_messages:

    print("\n\n")
    print("#" * 70)
    print("TEST:", test_name)
    print("#" * 70)

    print("\nSending request through ask_with_retry()...")

    response, error = ask_with_retry(message)

    # ======================================
    # Handle Error
    # ======================================

    if error:

        print("\nRequest failed.")
        print("Error:", error)

        continue

    # ======================================
    # Display Raw Response
    # ======================================

    print("\nRaw response:")
    print(response.text)

    # ======================================
    # Parse JSON
    # ======================================

    try:

        result = parse_response(response)

    except json.JSONDecodeError as e:

        print("\nJSON parsing failed:")
        print(e)

        continue

    # ======================================
    # Display Structured Result
    # ======================================

    try:

        print_result(message, result)

    except KeyError as e:

        print("\nRequired field missing:")
        print(e)