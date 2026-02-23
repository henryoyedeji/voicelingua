"""Tests for prompt generation utilities."""

from __future__ import annotations

from voicelingua.prompts import (
    SYSTEM_PROMPTS,
    build_detection_prompt,
    build_translation_prompt,
)


def test_build_translation_prompt_contains_languages() -> None:
    """The translation prompt should mention both source and target languages."""
    prompt = build_translation_prompt("Hello", "English", "French")
    assert "English" in prompt
    assert "French" in prompt


def test_build_translation_prompt_contains_text() -> None:
    """The translation prompt should contain the original text."""
    prompt = build_translation_prompt("How are you?", "English", "Spanish")
    assert "How are you?" in prompt


def test_build_detection_prompt_contains_text() -> None:
    """The detection prompt should contain the input text."""
    prompt = build_detection_prompt("Bonjour le monde")
    assert "Bonjour le monde" in prompt


def test_system_prompts_has_required_keys() -> None:
    """SYSTEM_PROMPTS should have entries for 'translate' and 'detect'."""
    assert "translate" in SYSTEM_PROMPTS
    assert "detect" in SYSTEM_PROMPTS
    assert len(SYSTEM_PROMPTS["translate"]) > 0
    assert len(SYSTEM_PROMPTS["detect"]) > 0


def test_build_translation_prompt_structure() -> None:
    """The translation prompt should follow the expected structure."""
    prompt = build_translation_prompt("Test input", "German", "Italian")
    assert "Translate" in prompt
    assert "German" in prompt
    assert "Italian" in prompt
    assert "Test input" in prompt


def test_build_detection_prompt_asks_question() -> None:
    """The detection prompt should frame the task as a question."""
    prompt = build_detection_prompt("こんにちは")
    assert "language" in prompt.lower()
    assert "こんにちは" in prompt
