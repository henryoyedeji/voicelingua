"""VoiceLingua — AI-powered real-time translation engine using local LLMs via Ollama."""

__version__ = "0.1.0"

from voicelingua.models import LanguageDetectionResult, TranslationResult, TranslatorConfig
from voicelingua.translator import Translator

__all__ = [
    "Translator",
    "TranslationResult",
    "LanguageDetectionResult",
    "TranslatorConfig",
]
