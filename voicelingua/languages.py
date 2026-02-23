"""Language registry, validation, and normalization."""

from __future__ import annotations

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "hi": "Hindi",
    "tr": "Turkish",
    "pl": "Polish",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "no": "Norwegian",
    "uk": "Ukrainian",
    "cs": "Czech",
    "ro": "Romanian",
    "el": "Greek",
    "he": "Hebrew",
    "th": "Thai",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "ms": "Malay",
    "sw": "Swahili",
    "yo": "Yoruba",
}

# Reverse mapping: lowercase name → code
_NAME_TO_CODE: dict[str, str] = {name.lower(): code for code, name in SUPPORTED_LANGUAGES.items()}

# Lowercase code set for fast lookup
_CODE_SET: set[str] = {code.lower() for code in SUPPORTED_LANGUAGES}


def validate_language(lang: str) -> bool:
    """Check whether *lang* (a code or full name) is supported.

    >>> validate_language("en")
    True
    >>> validate_language("English")
    True
    >>> validate_language("klingon")
    False
    """
    normalized = lang.strip().lower()
    return normalized in _CODE_SET or normalized in _NAME_TO_CODE


def normalize_language(lang: str) -> str:
    """Convert a language code or name to its canonical full name.

    Raises ``ValueError`` if the language is not supported.

    >>> normalize_language("en")
    'English'
    >>> normalize_language("french")
    'French'
    >>> normalize_language("Spanish")
    'Spanish'
    """
    normalized = lang.strip().lower()

    # Direct code match
    if normalized in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[normalized]

    # Lowercase code match (handles e.g. "EN")
    for code, name in SUPPORTED_LANGUAGES.items():
        if code.lower() == normalized:
            return name

    # Full name match
    if normalized in _NAME_TO_CODE:
        return SUPPORTED_LANGUAGES[_NAME_TO_CODE[normalized]]

    raise ValueError(
        f"Unsupported language: '{lang}'. "
        f"Supported languages: {', '.join(sorted(SUPPORTED_LANGUAGES.values()))}"
    )
