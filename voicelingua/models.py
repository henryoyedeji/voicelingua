"""Pydantic data models for translation results and configuration."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TranslationResult(BaseModel):
    """Result of a single translation request."""

    original: str = Field(description="Original input text")
    translated: str = Field(description="Translated output text")
    source_lang: str = Field(description="Source language name")
    target_lang: str = Field(description="Target language name")
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score of the translation (0.0–1.0)",
    )
    model: str = Field(description="LLM model used for translation")
    latency_ms: float = Field(description="Translation latency in milliseconds")


class LanguageDetectionResult(BaseModel):
    """Result of a language detection request."""

    text: str = Field(description="Input text that was analyzed")
    detected_lang: str = Field(description="Detected language name")
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score of the detection (0.0–1.0)",
    )


class TranslatorConfig(BaseModel):
    """Configuration for the Translator engine."""

    model: str = Field(
        default="qwen2.5:14b",
        description="Ollama model identifier",
    )
    ollama_url: str = Field(
        default="http://localhost:11434",
        description="Base URL of the Ollama API",
    )
    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for generation",
    )
    max_tokens: int = Field(
        default=2048,
        gt=0,
        description="Maximum number of tokens to generate",
    )
