from typing import Generator

import ollama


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
    HOST = "https://ollama.com"
    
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
