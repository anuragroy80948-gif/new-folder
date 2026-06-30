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


def build_payload(prompt_text):
    """Create the JSON payload for the OpenRouter chat completion request."""
    return {
        "model": "poolside/laguna-m.1:free",
        "messages": [{"role": "user", "content": prompt_text}],
    }


def call_openrouter(prompt_text):
    """Send a POST request to the OpenRouter completions endpoint and return the parsed JSON response."""
    api_key = load_api_key()
    if not api_key:
        raise EnvironmentError(
            f"API key not found. Please set {API_KEY_ENV_VAR} in your environment or in a .env file."
        )

    payload = build_payload(prompt_text)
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
    """Extract the assistant text from the OpenRouter response payload."""
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return None

    first_choice = choices[0]
    message = first_choice.get("message") or {}
    return message.get("content")


if __name__ == "__main__":
    user_prompt = input("Enter a prompt for OpenRouter: ")
    if not user_prompt:
        user_prompt = "Hello, please send a short greeting message."

    try:
        response_json = call_openrouter(user_prompt)
        assistant_text = extract_assistant_text(response_json)

        if assistant_text:
            print("\nAssistant response:\n")
            print(assistant_text)
        else:
            print("No assistant text found in the response.")
            print(json.dumps(response_json, indent=2))
    except Exception as exc:
        print(f"Error calling OpenRouter: {exc}")
