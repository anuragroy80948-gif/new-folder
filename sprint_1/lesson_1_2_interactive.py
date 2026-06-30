import json
import os
import urllib.request

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY_ENV_VAR = "OPENROUTER_API_KEY"


def load_api_key():
    """Load the OpenRouter API key from the environment or from a local .env file."""
    api_key = os.getenv(API_KEY_ENV_VAR)
    if api_key:
        return api_key

    env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key.strip() == API_KEY_ENV_VAR:
                    return value.strip().strip('"').strip("'")

    return None


def build_payload(user_message):
    """Build the JSON payload for a single user message."""
    return {
        "model": "poolside/laguna-m.1:free",
        "messages": [{"role": "user", "content": user_message}],
    }


def send_message(user_message):
    """Send the user message to OpenRouter and return the assistant response text."""
    api_key = load_api_key()
    if not api_key:
        raise EnvironmentError(
            f"API key not found. Please set {API_KEY_ENV_VAR} in your environment or in a .env file."
        )

    payload = build_payload(user_message)
    request_data = json.dumps(payload).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    request = urllib.request.Request(
        OPENROUTER_API_URL,
        data=request_data,
        headers=headers,
        method="POST",
    )

    with urllib.request.urlopen(request) as response:
        response_text = response.read().decode("utf-8")
        response_json = json.loads(response_text)

    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return None

    first_choice = choices[0]
    message = first_choice.get("message") or {}
    return message.get("content")


if __name__ == "__main__":
    print("OpenRouter Interactive Chat")
    print("Type 'exit' or 'quit' to end the session.\n")

    while True:
        user_input = input("You: ")
        if not user_input:
            continue

        normalized_input = user_input.strip().lower()
        if normalized_input in {"exit", "quit"}:
            print("Exiting chat.")
            break

        try:
            assistant_response = send_message(user_input)
            if assistant_response:
                print("Assistant:\n" + assistant_response + "\n")
            else:
                print("No response text was found in the OpenRouter reply.\n")
        except Exception as exc:
            print(f"Error calling OpenRouter: {exc}\n")
