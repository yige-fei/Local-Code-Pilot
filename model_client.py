"""Local Ollama model interface."""

import json
from urllib.request import Request, urlopen
from urllib.error import URLError

MODEL = (
    "hf.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M"
)
URL = "http://127.0.0.1:11434/api/chat"


def ask_model(prompt: str) -> str:
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {
            "num_ctx": 2048,
            "num_predict": 256
        }
    }

    request = Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            "Could not reach local Ollama."
        ) from exc

    return result["message"]["content"]
