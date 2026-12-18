
import requests
from . import config


def list_models():
    try:
        response = requests.get(
            f"{config.OLLAMA_BASE_URL}/api/tags",
            timeout=4
        )
        response.raise_for_status()

        return [
            model.get("name", "")
            for model in response.json().get("models", [])
        ]

    except requests.RequestException:
        return []


def choose_model():
    available = list_models()

    if config.OLLAMA_MODEL:
        return config.OLLAMA_MODEL

    qwen = [
        model for model in available
        if "qwen" in model.lower()
    ]

    return qwen[0] if qwen else (
        available[0] if available else ""
    )


def generate(prompt, system=None, temperature=0.1):

    model = choose_model()

    if not model:
        raise RuntimeError(
            "Ollama is not reachable or no local model is installed. "
            "Start Ollama and check `ollama list`."
        )

    system_prompt = system or (
        "You are a research assistant. "
        "Answer using only the supplied document evidence. "
        "Do not invent facts."
    )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": 4096,
            "num_predict": 300,
            "top_k": 30,
            "top_p": 0.9
        }
    }

    try:
        response = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=300
        )

        response.raise_for_status()

        result = response.json()

        answer = result.get(
            "message", {}
        ).get("content", "").strip()

        if not answer:
            raise RuntimeError(
                "Ollama returned an empty answer."
            )

        return answer, model

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Ollama generation failed: {exc}"
        ) from exc
