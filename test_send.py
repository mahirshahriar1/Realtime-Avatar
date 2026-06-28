import subprocess
import time
import json
import shlex # For safely quoting arguments (though less critical with list-based subprocess)

# --- Configuration ---
K_SECONDS_BETWEEN_CHUNKS = 0.5  # Tweakable: Interval between chunks in a conversation (seconds)
M_SECONDS_BETWEEN_CONVERSATIONS = 5.0 # Tweakable: Interval between conversations (seconds)

TARGET_URL = "http://localhost:5000/api/receive-chunk"
SESSION_ID_FOR_ALL = "test_convo_03" # Fixed session ID for all chunks
# --- End Configuration ---

# CONVERSATIONS_DATA = [
#     [  # Conversation 1: Tech Support
#         "Hello support I am having an issue with
#         my account login and it says password incorrect",
#         "but I am sure that it is right.",
#         "Could you please help me reset it or",
#         "check my account?"
#     ],
#     [  # Conversation 2: Ordering Food
#         "Hi I'd like to order a large pizza",
#         "with pepperoni and a side of garlic",
#         "bread and two cokes for my family.",
#         "Is delivery available to zip code ninety",
#         "twenty ten?",
#         "How long will it take?"
#     ],
#     [  # Conversation 3: Doctor Appointment
#         "Good morning doctor I've been feeling quite",
#         "tired lately and having headaches that started",
#         "about two weeks ago and I'm also",
#         "having trouble sleeping at night these days.",
#         "Should I be concerned about this?"
#     ],
#     [  # Conversation 4: Job Interview
#         "Thank you for meeting with me today",
#         "I'm very excited about this position at",
#         "your company and I have five years",
#         "of experience in software development and",
#         "I believe I would be a great",
#         "fit."
#     ],
#     [  # Conversation 5: Banking
#         "Hi I need to check my account",
#         "balance please and also I want to",
#         "transfer money from savings to checking about",
#         "five hundred dollars if that's possible today.",
#         "When will it show up?"
#     ],
#     [  # Conversation 6: Weather Chat
#         "It's really hot outside today isn't it",
#         "and the forecast said ninety five degrees",
#         "so I think we should stay inside",
#         "with the air conditioning on all day.",
#         "Maybe watch a movie instead?"
#     ],
#     [  # Conversation 7: Shopping
#         "Excuse me where is the electronics section",
#         "because I'm looking for a new phone",
#         "charger that's compatible with my iPhone model.",
#         "Do you have any wireless ones in",
#         "stock?"
#     ],
#     [  # Conversation 8: Travel Planning
#         "I want to book a flight to",
#         "New York next month preferably on a",
#         "Friday morning departure if that's available today.",
#         "What are the cheapest options available right",
#         "now?",
#         "I'm flexible with airlines."
#     ]
# ]

CONVERSATIONS_DATA = [
    [  # Conversation 1: Tech Support
        "Hello support I am having an issue with my account login and it says password incorrect.",
        "But I am sure that",
        "it is right.",
        "Could you please help me",
        "reset it or check my",
        "account?"
    ],
    [  # Conversation 2: Ordering Food
        "Hi I'd like to order a large pizza with pepperoni and a side of garlic bread and two cokes.",
        "Is delivery available to zip",
        "code ninety twenty ten?",
        "How long will it take?"
    ],
    [  # Conversation 3: Doctor Appointment
        "Good morning doctor I've been",
        "feeling quite tired lately and",
        "having headaches that started about",
        "two weeks ago.",
        "I'm also having trouble sleeping",
        "at night these days.",
        "Should I be concerned about",
        "this?"
    ],
    [  # Conversation 4: Job Interview
        "Thank you for meeting with",
        "me today.",
        "I'm very excited about this",
        "position at your company and",
        "I have five years of",
        "experience in software development.",
        "I believe I would be",
        "a great fit."
    ],
    [  # Conversation 5: Banking
        "Hi I need to check",
        "my account balance please.",
        "Also I want to transfer",
        "money from savings to checking",
        "about five hundred dollars if",
        "that's possible today.",
        "When will it show up?"
    ],
    [  # Conversation 6: Weather Chat
        "It's really hot outside today",
        "isn't it?",
        "The forecast said ninety five",
        "degrees so I think we",
        "should stay inside with the",
        "air conditioning on all day.",
        "Maybe watch a movie instead?"
    ],
    [  # Conversation 7: Shopping
        "Excuse me where is the",
        "electronics section?",
        "I'm looking for a new",
        "phone charger that's compatible with",
        "my iPhone model.",
        "Do you have any wireless",
        "ones in stock?"
    ],
    [  # Conversation 8: Travel Planning
        "I want to book a",
        "flight to New York next",
        "month preferably on a Friday",
        "morning departure.",
        "What are the cheapest options",
        "available right now?",
        "I'm flexible with airlines."
    ]
]
def send_chunk(session_id: str, chunk_text: str, url: str):
    """
    Sends a single chunk to the specified URL via curl.
    """
    payload = {
        "session_id": session_id,
        "chunk": chunk_text
    }
    payload_str = json.dumps(payload)

    command = [
        'curl',
        '-X', 'POST',
        '-H', 'Content-Type: application/json',
        '-d', payload_str,
        url
    ]

    print(f"  Sending: Session: {session_id}, Chunk: '{chunk_text}'")
    # print(f"  DEBUG: Executing: {' '.join(command)}") # Uncomment for full command debug

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
        # print(f"  Server Response: {result.stdout.strip()}") # Uncomment to see server stdout
        if result.stderr:
            print(f"  Curl Stderr: {result.stderr.strip()}")
    except subprocess.CalledProcessError as e:
        print(f"  ERROR sending chunk: {e}")
        print(f"  Stdout: {e.stdout}")
        print(f"  Stderr: {e.stderr}")
    except subprocess.TimeoutExpired:
        print(f"  ERROR: Timeout sending chunk to {url}")
    except FileNotFoundError:
        print("  ERROR: curl command not found. Please ensure curl is installed and in your PATH.")
    except Exception as e:
        print(f"  An unexpected ERROR occurred: {e}")

def main():
    """
    Main function to iterate through conversations and chunks.
    """
    if not CONVERSATIONS_DATA:
        print("No conversation data found. Exiting.")
        return

    num_conversations = len(CONVERSATIONS_DATA)

    for i, conversation_chunks in enumerate(CONVERSATIONS_DATA):
        print(f"\n--- Starting Conversation {i+1}/{num_conversations} (Using Session ID: {SESSION_ID_FOR_ALL}) ---")

        num_chunks_in_convo = len(conversation_chunks)
        for j, chunk in enumerate(conversation_chunks):
            send_chunk(SESSION_ID_FOR_ALL, chunk, TARGET_URL)

            if j < num_chunks_in_convo - 1: # Don't wait after the last chunk of a conversation
                # print(f"  Waiting {K_SECONDS_BETWEEN_CHUNKS}s...")
                time.sleep(K_SECONDS_BETWEEN_CHUNKS)

        print(f"--- Conversation {i+1} ended. ---")

        if i < num_conversations - 1: # Don't wait after the last conversation
            print(f"Waiting {M_SECONDS_BETWEEN_CONVERSATIONS}s before next conversation...")
            time.sleep(M_SECONDS_BETWEEN_CONVERSATIONS)

    print("\nAll conversations processed. Script finished.")

if __name__ == "__main__":
    # Before running, ensure your server is listening at TARGET_URL
    # e.g., python your_flask_server.py
    # And ensure 'curl' is installed on your system.
    main()
