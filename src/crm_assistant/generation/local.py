"""Local generation via Ollama.

Runs entirely on the machine: no AWS, no hosted API, no network call at query
time. Model weights are pulled once with `ollama pull`, exactly like the
embedding model, and inference never leaves the host.

Default model: Qwen2.5-7B-Instruct. Chosen over a larger model because the
architecture, not model size, is what this system depends on -- and because it
was measured to be completely reliable at the one job the router needs
(constrained intent classification: 15/15 intents, 15/15 entities, 100% valid
JSON, ~2.0s median on an M4).
"""

from __future__ import annotations

import time
from typing import Any

import httpx
import ollama

from crm_assistant.config import settings
from crm_assistant.logging import get_logger

from .base import Completion, GenerationError, LLMProvider

log = get_logger(__name__)


class OllamaProvider(LLMProvider):
    name = "local"

    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        self.model = model or settings.local_model
        self.host = host or settings.ollama_host
        self._client = ollama.Client(host=self.host)

    def _chat(self, system: str, user: str, **options: Any) -> dict[str, Any]:
        try:
            return self._client.chat(  # type: ignore[no-any-return]
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                **options,
            )
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError, OSError) as exc:
            raise self._translate(exc) from exc

    def _translate(self, exc: Exception) -> GenerationError:
        """Turn transport failures into something a user can act on."""
        detail = str(exc)
        if isinstance(exc, ollama.ResponseError) and "not found" in detail.lower():
            return GenerationError(
                f"Local model '{self.model}' is not installed. "
                f"Run: ollama pull {self.model}",
                provider=self.name,
            )
        if isinstance(exc, ConnectionError | httpx.ConnectError | OSError):
            return GenerationError(
                f"Cannot reach Ollama at {self.host}. "
                "Start it with: brew services start ollama",
                provider=self.name,
                retryable=True,
            )
        return GenerationError(
            f"Local generation failed: {detail}", provider=self.name, retryable=True
        )

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Completion:
        started = time.perf_counter()
        response = self._chat(
            system,
            user,
            options={"temperature": temperature, "num_predict": max_tokens},
        )
        elapsed = (time.perf_counter() - started) * 1000
        text = response.get("message", {}).get("content", "").strip()
        if not text:
            raise GenerationError(
                "Local model returned an empty response.", provider=self.name, retryable=True
            )
        return Completion(
            text=text,
            model=self.model,
            provider=self.name,
            # Ollama reports these as *_eval_count; absent on some builds.
            input_tokens=int(response.get("prompt_eval_count", 0) or 0),
            output_tokens=int(response.get("eval_count", 0) or 0),
            latency_ms=elapsed,
            estimated_cost_usd=0.0,  # local inference is free
        )

    def classify(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Constrained decoding against a JSON schema.

        `format=schema` makes Ollama restrict token sampling to strings the
        schema accepts, so malformed JSON is structurally impossible rather than
        merely unlikely. This is what makes routing dependable on a 7B model.
        """
        import json

        response = self._chat(
            system, user, format=schema, options={"temperature": 0}
        )
        raw = response.get("message", {}).get("content", "")
        try:
            parsed: dict[str, Any] = json.loads(raw)
        except json.JSONDecodeError as exc:  # pragma: no cover - schema prevents this
            raise GenerationError(
                f"Router returned unparseable JSON: {raw[:200]}", provider=self.name
            ) from exc
        return parsed

    def health(self) -> tuple[bool, str]:
        try:
            names = {m.get("model", "") for m in self._client.list().get("models", [])}
        except Exception as exc:  # noqa: BLE001 - health must never raise
            return False, f"Ollama unreachable at {self.host}: {exc}"
        if not any(n.startswith(self.model.split(":")[0]) for n in names):
            return False, f"model '{self.model}' not pulled (ollama pull {self.model})"
        return True, f"ollama {self.model} ready"
