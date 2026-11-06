"""The isolated local Ollama provider boundary."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol

from securedocai.domain.errors import (
    EmptyGenerationError,
    GenerationError,
    GenerationTimeoutError,
    MalformedGenerationResponseError,
    ModelNotAvailableError,
    OllamaUnavailableError,
)


class OllamaClientProtocol(Protocol):
    """Minimal provider contract used by the generation service."""

    def generate(self, model_name: str, prompt: str) -> str:
        """Generate text from one locally installed model."""


class OllamaClient:
    """Small HTTP client for an already-running local Ollama service."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        *,
        timeout_seconds: float = 120.0,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = max_tokens

    def check_available(self) -> None:
        request = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=min(5.0, self.timeout_seconds)):
                return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaUnavailableError(self.base_url, exc) from exc

    def model_available(self, model_name: str) -> bool:
        request = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(
                request, timeout=min(5.0, self.timeout_seconds)
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaUnavailableError(self.base_url, exc) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise GenerationError(
                "ollama",
                "Local Ollama returned malformed model metadata.",
                cause=exc,
            ) from exc
        models = payload.get("models")
        if not isinstance(models, list):
            raise GenerationError("ollama", "Local Ollama returned malformed model metadata.")
        return any(isinstance(item, dict) and item.get("name") == model_name for item in models)

    def generate(self, model_name: str, prompt: str) -> str:
        if not self.model_available(model_name):
            raise ModelNotAvailableError(model_name)
        payload = json.dumps(
            {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except TimeoutError as exc:
            raise GenerationTimeoutError(model_name, self.timeout_seconds) from exc
        except urllib.error.HTTPError as exc:
            if exc.code in {404, 400}:
                raise ModelNotAvailableError(model_name) from exc
            raise GenerationError(
                model_name,
                "Local Ollama generation request failed.",
                cause=exc,
            ) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise OllamaUnavailableError(self.base_url, exc) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise MalformedGenerationResponseError(model_name) from exc
        if not isinstance(response_payload, dict):
            raise MalformedGenerationResponseError(model_name)
        text = response_payload.get("response")
        if not isinstance(text, str):
            raise MalformedGenerationResponseError(model_name)
        text = text.strip()
        if not text:
            raise EmptyGenerationError(model_name)
        return text
