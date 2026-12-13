"""An opt-in OpenRouter client with a local response cache and a call cap."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..data import write_json
from ..sources.readers import digest
from .settings import MODEL_TIMEOUT

API = "https://openrouter.ai/api/v1/chat/completions"


class Router:
    def __init__(self, cache: Path, *, max_calls: int, max_writer_tokens: int):
        self.cache = cache
        self.limit = max_calls
        self.max_writer_tokens = max_writer_tokens
        self.calls = 0
        self.hits = 0

    def writer_limit(self, name, message, cap):
        return min(self.max_writer_tokens, cap)

    def post(self, ident, body):
        import requests

        key = digest(
            json.dumps([ident, body], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        )
        path = self.cache / (key + ".json")
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        token = os.environ.get("OPENROUTER_API_KEY")
        if not token:
            raise ValueError("Set OPENROUTER_API_KEY to execute live requests")
        if self.calls >= self.limit:
            raise RuntimeError(
                "Reached max_calls for this invocation. Completed API calls are cached."
            )
        self.calls += 1
        response = requests.post(
            API,
            headers={"Authorization": f"Bearer {token}"},
            json=body,
            allow_redirects=False,
            timeout=MODEL_TIMEOUT,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Provider returned HTTP {response.status_code}. Check the model and quota."
            )
        obj = response.json()
        if not obj.get("choices") or obj.get("error"):
            raise RuntimeError(
                "Provider returned no choices. Check the model and request parameters."
            )
        choice = obj["choices"][0]
        message = choice.get("message") or {}
        # Store only the fields consumed by the editor and clause splitter.
        reply = {
            "model": obj.get("model") or "",
            "choices": [
                {
                    "finish_reason": choice.get("finish_reason"),
                    "error": bool(choice.get("error")),
                    "message": {
                        "content": message.get("content"),
                        "refusal": bool(message.get("refusal")),
                    },
                }
            ],
        }
        write_json(path, reply)
        return reply
