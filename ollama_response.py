from typing import Generator

import dotenv
import ollama


def load_api_key() -> str | None:
    """
    Load API key from .env file

    :return: API key or None if not found
    :rtype: str
    """

    try:
        env_file = dotenv.find_dotenv(
            filename=".env", raise_error_if_not_found=True, usecwd=True,
        )

        OLLAMA_API_KEY = dotenv.get_key(
            dotenv_path=env_file, key_to_get="OLLAMA_API_KEY"
        )

        return OLLAMA_API_KEY

    except (FileNotFoundError, IOError) as err:
        print(f"Warning: .env file not found. Functions dependent upon the cloud API will not be available.")
        return None


def print_chat_response(model: str, messages: list[dict], stream: bool = True) -> None:
    """
    Print a model response using ollama.chat()
    """

    print(f"Awaiting response from {model}...")

    response: ollama.ChatResponse | Generator = ollama.chat(
        model=model, messages=messages, stream=stream
    )

    if stream:
        for chunk in response:
            print(chunk["message"]["content"], end="", flush=True)
    else:
        print(response["message"]["content"])

    return None


def print_client_response(
    model: str, messages: list[dict], stream: bool = True
) -> None:
    """
    Print a model response using ollama.Client()
    """

    client: ollama.Client = ollama.Client()

    print(f"Using Client(). Awaiting response from {model}...")
    for chunk in client.chat(model=model, messages=messages, stream=stream):
        print(chunk["message"]["content"], end="", flush=True)


def main() -> None:
    HOST: str = "https://ollama.com"
    OLLAMA_API_KEY: str | None = load_api_key()

    # Define the model and messages
    model: str = "gpt-oss:120b-cloud"

    messages: list[dict] = [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        {
            "role": "user",
            "content": "Write 500 words on Pomeranians.",
        },
    ]

    print_chat_response(model=model, messages=messages, stream=True)
    print()
    print_client_response(model=model, messages=messages, stream=True)

    return None


if __name__ == "__main__":
    main()
