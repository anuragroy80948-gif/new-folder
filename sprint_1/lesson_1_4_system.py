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


def build_payload(messages):
    """Build the JSON payload with system instructions and conversation history."""
    return {
        "model": "poolside/laguna-m.1:free",
        "messages": messages,
    }


def call_openrouter(messages):
    """Send the conversation with system instructions to OpenRouter."""
    api_key = load_api_key()
    if not api_key:
        raise EnvironmentError(
            f"API key not found. Please set {API_KEY_ENV_VAR} in your environment or in a .env file."
        )

    payload = build_payload(messages)
    data = json.dumps(payload).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    request = urllib.request.Request(
        OPENROUTER_API_URL,
        data=data,
        headers=headers,
        method="POST",
    )

    with urllib.request.urlopen(request) as response:
        response_text = response.read().decode("utf-8")
        return json.loads(response_text)


def extract_assistant_text(response_json):
    """Extract the assistant's reply from the OpenRouter response."""
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return None

    first_choice = choices[0]
    message = first_choice.get("message") or {}
    return message.get("content")


def main():
    """Run an interactive chat session with system persona instructions."""
    system_message = {
        "role": "system",
        "content": (
            "You are a friendly and helpful assistant. Answer the user clearly, "
            "respect their instructions, and keep responses concise and polite."
        ),
    }

    messages = [system_message]

    print("OpenRouter Chat with System Persona")
    print("Type 'exit' or 'quit' to end the session.\n")

    while True:
        user_input = input("You: ")
        if not user_input:
            continue

        normalized_input = user_input.strip().lower()
        if normalized_input in {"exit", "quit"}:
            print("Exiting chat.")
            break

        messages.append({"role": "user", "content": user_input})

        try:
            response_json = call_openrouter(messages)
            assistant_text = extract_assistant_text(response_json)

            if assistant_text:
                messages.append({"role": "assistant", "content": assistant_text})
                print("Assistant:\n" + assistant_text + "\n")
            else:
                print("No assistant text found in the response.\n")
        except Exception as exc:
            print(f"Error calling OpenRouter: {exc}\n")


if __name__ == "__main__":
    main()
