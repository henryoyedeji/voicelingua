"""Tests for the Translator engine — all Ollama HTTP calls are mocked."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from voicelingua.models import TranslationResult
from voicelingua.translator import TranslationError, Translator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_chat_response(content: str) -> httpx.Response:
    """Build a fake ``httpx.Response`` that mimics Ollama's /api/chat output."""
    body = json.dumps({"message": {"role": "assistant", "content": content}})
    return httpx.Response(status_code=200, content=body.encode(), request=httpx.Request("POST", "http://test"))


def _mock_stream_lines(chunks: list[str], *, done_last: bool = True) -> list[str]:
    """Build newline-delimited JSON lines for a streaming response."""
    lines: list[str] = []
    for i, chunk in enumerate(chunks):
        is_done = done_last and (i == len(chunks) - 1)
        lines.append(json.dumps({
            "message": {"role": "assistant", "content": chunk},
            "done": is_done,
        }))
    return lines


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_translate_returns_result() -> None:
    """translate() should return a TranslationResult with the translated text."""
    translator = Translator(model="test-model")

    mock_response = _mock_chat_response("Bonjour, comment allez-vous ?")

    with patch("voicelingua.translator.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        result = await translator.translate("Hello, how are you?", "English", "French")

    assert isinstance(result, TranslationResult)
    assert result.translated == "Bonjour, comment allez-vous ?"
    assert result.source_lang == "English"
    assert result.target_lang == "French"
    assert result.model == "test-model"
    assert result.latency_ms >= 0


@pytest.mark.asyncio
async def test_translate_with_language_codes() -> None:
    """translate() should accept language codes like 'en', 'fr'."""
    translator = Translator()

    mock_response = _mock_chat_response("Hola")

    with patch("voicelingua.translator.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        result = await translator.translate("Hello", "en", "es")

    assert result.translated == "Hola"
    assert result.source_lang == "English"
    assert result.target_lang == "Spanish"


@pytest.mark.asyncio
async def test_stream_translate_yields_chunks() -> None:
    """stream_translate() should yield chunks from the streaming response."""
    translator = Translator()

    lines = _mock_stream_lines(["Bon", "jour", "!"])

    async def fake_aiter_lines():
        for line in lines:
            yield line

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.aiter_lines = fake_aiter_lines
    mock_response.__aenter__ = AsyncMock(return_value=mock_response)
    mock_response.__aexit__ = AsyncMock(return_value=False)

    with patch("voicelingua.translator.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.stream = MagicMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        chunks: list[str] = []
        async for chunk in translator.stream_translate("Hello!", "en", "fr"):
            chunks.append(chunk)

    assert chunks == ["Bon", "jour", "!"]


@pytest.mark.asyncio
async def test_detect_language() -> None:
    """detect_language() should return the detected language name."""
    translator = Translator()

    mock_response = _mock_chat_response("Japanese")

    with patch("voicelingua.translator.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        result = await translator.detect_language("こんにちは世界")

    assert result == "Japanese"


@pytest.mark.asyncio
async def test_batch_translate() -> None:
    """batch_translate() should return results for all input texts."""
    translator = Translator()

    responses = [
        _mock_chat_response("Guten Morgen"),
        _mock_chat_response("Danke"),
        _mock_chat_response("Auf Wiedersehen"),
    ]
    call_count = 0

    async def side_effect(*args, **kwargs):
        nonlocal call_count
        resp = responses[call_count]
        call_count += 1
        return resp

    with patch("voicelingua.translator.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=side_effect)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        results = await translator.batch_translate(
            ["Good morning", "Thank you", "Goodbye"],
            "en",
            "de",
        )

    assert len(results) == 3
    assert results[0].translated == "Guten Morgen"
    assert results[1].translated == "Danke"
    assert results[2].translated == "Auf Wiedersehen"


@pytest.mark.asyncio
async def test_translate_unsupported_language_raises() -> None:
    """translate() should raise ValueError for unsupported languages."""
    translator = Translator()

    with pytest.raises(ValueError, match="Unsupported language"):
        await translator.translate("Hello", "English", "Klingon")


@pytest.mark.asyncio
async def test_translate_connection_error_raises() -> None:
    """translate() should raise TranslationError when Ollama is unreachable."""
    translator = Translator(ollama_url="http://localhost:99999")

    with patch("voicelingua.translator.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=httpx.ConnectError("Connection refused")
        )
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        with pytest.raises(TranslationError, match="Failed to connect"):
            await translator.translate("Hello", "en", "fr")


@pytest.mark.asyncio
async def test_translate_http_error_raises() -> None:
    """translate() should raise TranslationError on HTTP error status."""
    translator = Translator()

    mock_request = httpx.Request("POST", "http://test")
    mock_resp = httpx.Response(status_code=500, content=b"Internal Server Error", request=mock_request)

    with patch("voicelingua.translator.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        with pytest.raises(TranslationError, match="status 500"):
            await translator.translate("Hello", "en", "fr")


@pytest.mark.asyncio
async def test_from_config() -> None:
    """Translator.from_config() should create a correctly configured instance."""
    from voicelingua.models import TranslatorConfig

    config = TranslatorConfig(
        model="llama3:8b",
        ollama_url="http://myhost:11434",
        temperature=0.7,
        max_tokens=4096,
    )
    translator = Translator.from_config(config)

    assert translator.model == "llama3:8b"
    assert translator.ollama_url == "http://myhost:11434"
    assert translator.temperature == 0.7
    assert translator.max_tokens == 4096
