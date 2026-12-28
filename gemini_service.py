"""Small, testable wrapper around Gemini with graceful degradation and limits."""

from __future__ import annotations

import json
import time


def parse_json_response(text: str | None):
    """Parse JSON from a model response, tolerating markdown fences."""
    if not isinstance(text, str):
        return None
    cleaned = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    starts = [(cleaned.find(ch), ch) for ch in ("[", "{") if cleaned.find(ch) != -1]
    if not starts:
        return None
    start, opening = min(starts)
    closing = "]" if opening == "[" else "}"
    end = cleaned.rfind(closing)
    if end <= start:
        return None
    try:
        return json.loads(cleaned[start:end + 1])
    except Exception:
        return None


class GeminiService:
    """Session-scoped Gemini helper.

    The client is injected so tests and deployments can run without credentials.
    Every attempt counts toward the session limit; failures return a status
    instead of raising or exposing prompt content.
    """

    def __init__(
        self,
        client,
        model_name: str,
        max_calls: int = 6,
        max_retries: int = 2,
        backoff_seconds: float = 1.0,
    ):
        self.client = client
        self.model_name = model_name
        self.max_calls = max(0, int(max_calls))
        self.max_retries = max(1, int(max_retries))
        self.backoff_seconds = max(0.0, float(backoff_seconds))
        self.calls = 0
        self.last_status = "not_configured" if client is None else "idle"

    @property
    def configured(self) -> bool:
        return self.client is not None

    @property
    def limit_reached(self) -> bool:
        return self.calls >= self.max_calls

    def generate_text(self, prompt: str, temperature: float = 0.1, max_retries: int | None = None):
        """Return (text, status). Status is one of ok, not_configured,
        empty_prompt, limit_reached, rate_limited, api_error, empty_response."""
        if self.client is None:
            self.last_status = "not_configured"
            return None, self.last_status
        if not isinstance(prompt, str) or not prompt.strip():
            self.last_status = "empty_prompt"
            return None, self.last_status
        attempts = self.max_retries if max_retries is None else max(1, int(max_retries))
        last_status = "api_error"
        for attempt in range(attempts):
            if self.calls >= self.max_calls:
                if attempt == 0:
                    last_status = "limit_reached"
                self.last_status = last_status
                return None, last_status
            self.calls += 1
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "temperature": temperature,
                    },
                )
                text = getattr(response, "text", None)
                if isinstance(text, str) and text.strip():
                    self.last_status = "ok"
                    return text, "ok"
                last_status = "empty_response"
            except Exception as exc:
                code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                if code in (429, "429", 503, "503", 500, "500") or any(
                    token in str(exc).lower() for token in ("429", "503", "quota", "rate limit", "unavailable")
                ):
                    last_status = "rate_limited"
                else:
                    last_status = "api_error"
            if attempt < attempts - 1 and self.backoff_seconds > 0:
                time.sleep(self.backoff_seconds * (2 ** attempt))
        self.last_status = last_status
        return None, last_status
