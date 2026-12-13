"""OpenRouter chat-completions client shared by answering and chunk enrichment."""

from __future__ import annotations

from typing import Any

import requests

CHAT_COMPLETIONS_PATH = "/chat/completions"


class OpenRouterError(RuntimeError):
    """Raised when an OpenRouter request cannot produce a usable response."""


def chat_completion(
    messages: list[dict[str, str]],
    api_key: str | None,
    model: str,
    base_url: str,
) -> str:
    if not api_key:
        raise OpenRouterError("Set OPENROUTER_API_KEY in .env or enter it in Settings.")
    if not model.strip():
        raise OpenRouterError("Enter an OpenRouter model ID in Settings.")

    try:
        response = requests.post(
            f"{base_url.rstrip('/')}{CHAT_COMPLETIONS_PATH}",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model.strip(), "messages": messages},
            timeout=120,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        raise OpenRouterError(f"Could not reach OpenRouter: {exc}") from exc

    if 300 <= response.status_code < 400:
        raise OpenRouterError(
            f"OpenRouter redirected the request (HTTP {response.status_code}); "
            "redirects are not allowed."
        )
    if not response.ok:
        try:
            payload: Any = response.json()
        except ValueError:
            payload = None
        error = payload.get("error") if isinstance(payload, dict) else None
        detail = error.get("message") if isinstance(error, dict) else None
        if not isinstance(detail, str) or not detail.strip():
            detail = response.reason or "request failed"
        raise OpenRouterError(f"OpenRouter returned HTTP {response.status_code}: {detail}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise OpenRouterError("OpenRouter returned invalid JSON.") from exc

    choices = payload.get("choices") if isinstance(payload, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        answer = content.strip()
    elif isinstance(content, list):
        answer = "".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ).strip()
    else:
        answer = ""
    if not answer:
        raise OpenRouterError("OpenRouter returned an empty or unsupported response.")
    return answer
