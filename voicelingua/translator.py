"""Core translation engine — async interface to Ollama for translation tasks."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from voicelingua.languages import normalize_language, validate_language
from voicelingua.models import TranslationResult, TranslatorConfig
from voicelingua.prompts import (
    SYSTEM_PROMPTS,
    build_detection_prompt,
    build_translation_prompt,
)


class TranslationError(Exception):
    """Raised when a translation request fails."""


class Translator:
    """Async translation engine backed by a local Ollama LLM.

    Parameters
    ----------
    model:
        Ollama model identifier (e.g. ``"qwen2.5:14b"``).
    ollama_url:
        Base URL of the running Ollama instance.
    temperature:
        Sampling temperature for generation.
    max_tokens:
        Maximum number of tokens to generate.
    """

    def __init__(
        self,
        model: str = "qwen2.5:14b",
        ollama_url: str = "http://localhost:11434",
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> None:
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens

    @classmethod
    def from_config(cls, config: TranslatorConfig) -> Translator:
        """Create a :class:`Translator` from a :class:`TranslatorConfig`."""
        return cls(
            model=config.model,
            ollama_url=config.ollama_url,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> TranslationResult:
        """Translate *text* from *source_lang* to *target_lang*.

        Returns a :class:`TranslationResult` with the translated text and metadata.

        Raises
        ------
        ValueError
            If either language is unsupported.
        TranslationError
            If the Ollama API request fails.
        """
        source = self._validate_lang(source_lang)
        target = self._validate_lang(target_lang)

        prompt = build_translation_prompt(text, source, target)
        start = time.perf_counter()
        translated = await self._generate(SYSTEM_PROMPTS["translate"], prompt)
        latency_ms = (time.perf_counter() - start) * 1000

        return TranslationResult(
            original=text,
            translated=translated.strip(),
            source_lang=source,
            target_lang=target,
            confidence=1.0,
            model=self.model,
            latency_ms=latency_ms,
        )

    async def stream_translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> AsyncGenerator[str, None]:
        """Stream-translate *text*, yielding translated chunks as they arrive.

        Yields
        ------
        str
            Incremental token strings from the LLM.

        Raises
        ------
        ValueError
            If either language is unsupported.
        TranslationError
            If the Ollama API request fails.
        """
        source = self._validate_lang(source_lang)
        target = self._validate_lang(target_lang)

        prompt = build_translation_prompt(text, source, target)
        async for chunk in self._stream(SYSTEM_PROMPTS["translate"], prompt):
            yield chunk

    async def detect_language(self, text: str) -> str:
        """Detect the language of *text*.

        Returns the canonical English language name (e.g. ``"Japanese"``).

        Raises
        ------
        TranslationError
            If the Ollama API request fails.
        """
        prompt = build_detection_prompt(text)
        detected = await self._generate(SYSTEM_PROMPTS["detect"], prompt)
        return detected.strip()

    async def batch_translate(
        self,
        texts: list[str],
        source_lang: str,
        target_lang: str,
    ) -> list[TranslationResult]:
        """Translate multiple texts concurrently.

        Parameters
        ----------
        texts:
            List of strings to translate.
        source_lang:
            Source language code or name.
        target_lang:
            Target language code or name.

        Returns
        -------
        list[TranslationResult]
            Results in the same order as the input texts.
        """
        import asyncio

        tasks = [self.translate(t, source_lang, target_lang) for t in texts]
        return list(await asyncio.gather(*tasks))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_lang(self, lang: str) -> str:
        """Validate and normalize a language identifier."""
        if not validate_language(lang):
            raise ValueError(
                f"Unsupported language: '{lang}'. Use a supported language code or name."
            )
        return normalize_language(lang)

    def _build_payload(self, system: str, prompt: str, *, stream: bool = False) -> dict[str, Any]:
        """Build the JSON payload for the Ollama ``/api/chat`` endpoint."""
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": stream,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

    async def _generate(self, system: str, prompt: str) -> str:
        """Send a non-streaming chat request and return the full response text."""
        payload = self._build_payload(system, prompt, stream=False)
        url = f"{self.ollama_url}/api/chat"

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                return data["message"]["content"]
        except httpx.HTTPStatusError as exc:
            raise TranslationError(
                f"Ollama API returned status {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.RequestError as exc:
            raise TranslationError(
                f"Failed to connect to Ollama at {self.ollama_url}: {exc}"
            ) from exc
        except (KeyError, TypeError) as exc:
            raise TranslationError(f"Unexpected response format from Ollama: {exc}") from exc

    async def _stream(self, system: str, prompt: str) -> AsyncGenerator[str, None]:
        """Send a streaming chat request and yield token chunks."""
        payload = self._build_payload(system, prompt, stream=True)
        url = f"{self.ollama_url}/api/chat"

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        import json

                        data = json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if data.get("done", False):
                            return
        except httpx.HTTPStatusError as exc:
            raise TranslationError(
                f"Ollama API returned status {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.RequestError as exc:
            raise TranslationError(
                f"Failed to connect to Ollama at {self.ollama_url}: {exc}"
            ) from exc
