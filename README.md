# VoiceLingua

AI-powered real-time translation engine using local LLMs via [Ollama](https://ollama.com). Translate text between 20+ languages with streaming support, language detection, and batch processing — all running locally on your hardware.

## Features

- **Real-time translation** — Translate text between 20+ languages using state-of-the-art local LLMs
- **Streaming output** — Stream translated tokens as they're generated for responsive UIs
- **Language detection** — Automatically identify the language of input text
- **Batch translation** — Translate multiple texts concurrently with asyncio
- **Fully local** — All processing happens on-device via Ollama; no data leaves your machine
- **Async-first** — Built on `httpx` and `asyncio` for high-throughput, non-blocking I/O
- **Configurable** — Swap models, adjust temperature, and tune generation parameters

## Architecture

```mermaid
graph LR
    A[Client Code] --> B[Translator]
    B --> C[Prompt Builder]
    C --> D[Ollama API]
    D --> E[Local LLM]
    E --> D
    D --> B
    B --> A

    subgraph VoiceLingua
        B
        C
        F[Models]
        G[Languages]
    end

    B --> F
    B --> G
    C --> G
```

### Module Breakdown

| Module          | Responsibility                                             |
| --------------- | ---------------------------------------------------------- |
| `translator.py` | Core translation engine — translate, stream, detect, batch |
| `models.py`     | Pydantic data models for results and configuration         |
| `prompts.py`    | Prompt engineering for translation and detection tasks     |
| `languages.py`  | Language registry, validation, and normalization           |

## Installation

```bash
# 1. Install Ollama (https://ollama.com)
curl -fsSL https://ollama.com/install.sh | sh

# 2. Pull a model
ollama pull qwen2.5:14b

# 3. Install VoiceLingua
pip install -e ".[dev]"
```

## Quick Start

```python
import asyncio
from voicelingua import Translator

async def main():
    translator = Translator()

    # Basic translation
    result = await translator.translate(
        "Hello, how are you?",
        source_lang="English",
        target_lang="French",
    )
    print(result.translated)  # "Bonjour, comment allez-vous ?"
    print(f"Latency: {result.latency_ms:.0f}ms")

    # Streaming translation
    async for chunk in translator.stream_translate(
        "The weather is beautiful today.",
        source_lang="English",
        target_lang="Spanish",
    ):
        print(chunk, end="", flush=True)
    print()

    # Language detection
    lang = await translator.detect_language("こんにちは世界")
    print(lang)  # "Japanese"

    # Batch translation
    texts = ["Good morning", "Thank you", "Goodbye"]
    results = await translator.batch_translate(
        texts, source_lang="English", target_lang="German",
    )
    for r in results:
        print(f"{r.original} → {r.translated}")

asyncio.run(main())
```

## Configuration

```python
from voicelingua import Translator, TranslatorConfig

config = TranslatorConfig(
    model="qwen2.5:14b",
    ollama_url="http://localhost:11434",
    temperature=0.3,
    max_tokens=2048,
)

translator = Translator.from_config(config)
```

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT
