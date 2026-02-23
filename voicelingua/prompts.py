"""Prompt engineering for translation and language detection tasks."""

from __future__ import annotations

SYSTEM_PROMPTS: dict[str, str] = {
    "translate": (
        "You are a professional translator. "
        "Translate the user's text accurately and naturally into the target language. "
        "Preserve the original tone, style, and formatting. "
        "Output ONLY the translated text — no explanations, notes, or commentary."
    ),
    "detect": (
        "You are a language identification expert. "
        "Identify the language of the provided text. "
        "Respond with ONLY the English name of the language (e.g. 'French', 'Japanese'). "
        "Do not include any other text, punctuation, or explanation."
    ),
}


def build_translation_prompt(text: str, source_lang: str, target_lang: str) -> str:
    """Build the user prompt for a translation request.

    Parameters
    ----------
    text:
        The text to translate.
    source_lang:
        The source language name (e.g. ``"English"``).
    target_lang:
        The target language name (e.g. ``"French"``).

    Returns
    -------
    str
        A formatted prompt string for the LLM.
    """
    return (
        f"Translate the following text from {source_lang} to {target_lang}.\n\n"
        f"Text:\n{text}"
    )


def build_detection_prompt(text: str) -> str:
    """Build the user prompt for a language detection request.

    Parameters
    ----------
    text:
        The text whose language should be detected.

    Returns
    -------
    str
        A formatted prompt string for the LLM.
    """
    return f"What language is the following text written in?\n\n{text}"
