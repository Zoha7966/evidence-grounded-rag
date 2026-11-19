from google import genai


# ============================================================
# 1. GEMINI CLIENT
# ============================================================

client = genai.Client()

MODEL = "gemini-3.6-flash"


# ============================================================
# 2. TOOL FUNCTION
# ============================================================

def check_ticket_status(ticket_id: str) -> dict:
    """Looks up the current status of a support ticket.

    Args:
        ticket_id: The support ticket ID, e.g. TCK-4521
    """

    # Fake database result
    return {
        "ticket_id": ticket_id,
        "status": "in_progress",
        "eta_hours": 137
    }


# ============================================================
# 3. CREATE CHAT WITH TOOL
# ============================================================

chat = client.chats.create(
    model=MODEL,
    config={
        "tools": [check_ticket_status]
    }
)


# ============================================================
# 4. FIRST TOOL-CALLING TEST
# ============================================================

print("=" * 70)
print("TEST 1 — REAL TOOL CALLING")
print("=" * 70)

message_1 = (
    "What's the status of my ticket TCK-4521? "
    "When will it be resolved?"
)

print("\nUser:")
print(message_1)

response_1 = chat.send_message(message_1)

print("\nModel response:")
print(response_1.text)


# ============================================================
# 5. VERIFY THE REAL TOOL RESULT
# ============================================================

print("\n" + "=" * 70)
print("CHECKING FOR 137 HOURS")
print("=" * 70)

if "137" in response_1.text:
    print("PASSED")
    print("The answer contains 137 hours.")
    print("This confirms the tool result reached the model's answer.")
else:
    print("NOT CONFIRMED")
    print("The answer does not contain 137.")


# ============================================================
# 6. GET CHAT HISTORY
# ============================================================

print("\n" + "=" * 70)
print("CHAT HISTORY")
print("=" * 70)

# SDK versions may expose history differently.
if hasattr(chat, "get_history"):
    history = chat.get_history()
    print("\nUsing chat.get_history()")

elif hasattr(chat, "history"):
    history = chat.history
    print("\nUsing chat.history")

else:
    history = None
    print("\nNo history API found on this SDK version.")


# ============================================================
# 7. PRINT HISTORY
# ============================================================

if history is not None:

    print("\nFull history structure:")
    print(history)

    print("\n" + "=" * 70)
    print("HISTORY ITEMS")
    print("=" * 70)

    for i, item in enumerate(history):

        print(f"\n--- History item {i} ---")
        print(item)

else:

    print("\nHistory could not be retrieved.")


# ============================================================
# 8. SECOND TEST — CHANGE ETA TO 9999
# ============================================================

print("\n\n")
print("=" * 70)
print("TEST 2 — CHANGE TOOL RESULT TO 9999")
print("=" * 70)


# Change the actual function's fake database result.
# The model should now receive 9999 from the tool.

def check_ticket_status(ticket_id: str) -> dict:
    """Looks up the current status of a support ticket.

    Args:
        ticket_id: The support ticket ID, e.g. TCK-4521
    """

    return {
        "ticket_id": ticket_id,
        "status": "in_progress",
        "eta_hours": 9999
    }


# IMPORTANT:
# The existing chat was created with the OLD function object.
# Therefore create a NEW chat so it uses the modified function.

chat_2 = client.chats.create(
    model=MODEL,
    config={
        "tools": [check_ticket_status]
    }
)


message_2 = (
    "What's the status of my ticket TCK-4521? "
    "When will it be resolved?"
)

print("\nUser:")
print(message_2)

response_2 = chat_2.send_message(message_2)

print("\nModel response:")
print(response_2.text)


# ============================================================
# 9. VERIFY 9999
# ============================================================

print("\n" + "=" * 70)
print("CHECKING FOR 9999 HOURS")
print("=" * 70)

if "9,p999" in response_2.text:

    print("PASSED")
    print("The answer contains 9999 hours.")
    print("The model used the changed tool return value.")

else:

    print("NOT CONFIRMED")
    print("The answer does not contain 9999.")


# ============================================================
# 10. SECOND CHAT HISTORY
# ============================================================

print("\n" + "=" * 70)
print("SECOND CHAT HISTORY")
print("=" * 70)

if hasattr(chat_2, "get_history"):
    history_2 = chat_2.get_history()
    print("\nUsing chat_2.get_history()")

elif hasattr(chat_2, "history"):
    history_2 = chat_2.history
    print("\nUsing chat_2.history")

else:
    history_2 = None
    print("\nNo history API found.")


if history_2 is not None:

    print("\nFull second history:")
    print(history_2)

    print("\n" + "=" * 70)
    print("SECOND HISTORY ITEMS")
    print("=" * 70)

    for i, item in enumerate(history_2):

        print(f"\n--- History item {i} ---")
        print(item)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n\n")
print("=" * 70)
print("TOOL CALLING VERIFICATION COMPLETE")
print("=" * 70)

print("""
What we tested:

1. Python function supplied through tools=[...]
2. Model receives a user request requiring ticket information
3. Model can decide to call the Python function
4. Function receives ticket_id = TCK-4521
5. Function returns eta_hours = 137
6. Model uses the real returned value in its answer
7. Chat history is inspected for the function call/response
8. Function result is changed from 137 to 9999
9. A new chat is created with the changed function
10. Model is tested again to see whether its answer changes to 9999
""")
