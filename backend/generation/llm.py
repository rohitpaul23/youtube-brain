"""
Step 7b — LLM connector
=========================
Handles generation against two backends:
  - Ollama (default, free, runs locally — zero cost forever)
  - Claude API (optional, better quality, uses $5 free credit then paid)

Switching is controlled by a single env var: LLM_BACKEND=ollama|claude

Why two backends and not just one?
  Ollama is the right default for a zero-cost project:
    - Completely free, works offline, no rate limits
    - llama3.2:3b or qwen2.5:3b run on a laptop CPU in ~3-5 seconds per answer
    - No data sent to any external service — privacy-safe for personal use

  Claude API is the quality upgrade:
    - claude-haiku-4-5 costs ~$0.001 per answer (negligible with free credit)
    - Significantly better instruction following and citation discipline
    - The system prompt grounding rules work more reliably with Claude
    - Worth switching when demoing or deploying publicly

Both backends receive identical prompts from the prompt builder. The
quality difference comes from the model, not the prompt structure.

Ollama setup (one-time, ~2 minutes):
  1. Install: https://ollama.ai
  2. Pull model: ollama pull llama3.2:3b
  3. Start server: ollama serve   (or it starts automatically on macOS/Windows)
  4. Set in .env: LLM_BACKEND=ollama, OLLAMA_MODEL=llama3.2:3b
"""

import logging
import os
from typing import Dict, Optional

logger = logging.getLogger(__name__)


# ─── Response type ────────────────────────────────────────────────────────────

class LLMResponse:
    """Unified response from either backend."""

    def __init__(
        self,
        text: str,
        model: str,
        backend: str,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
    ):
        self.text = text
        self.model = model
        self.backend = backend
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def __repr__(self) -> str:
        return (
            f"LLMResponse(backend={self.backend!r}, model={self.model!r}, "
            f"tokens={self.input_tokens}+{self.output_tokens}, "
            f"text={self.text[:60]!r}...)"
        )


# ─── Ollama backend ───────────────────────────────────────────────────────────

def _call_ollama(
    system: str,
    user: str,
    model: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
) -> LLMResponse:
    """
    Call a local Ollama model.

    Ollama exposes an OpenAI-compatible /v1/chat/completions endpoint
    so we can use the openai Python client pointed at localhost.

    Args:
        system:      System prompt text
        user:        User message text (context + question)
        model:       Ollama model name (e.g. "llama3.2:3b", "qwen2.5:7b")
        base_url:    Ollama server URL (default: http://localhost:11434/v1)
        temperature: Generation temperature (0.0 for grounded RAG)
        max_tokens:  Max output tokens

    Common models (free, pull once with `ollama pull <name>`):
      llama3.2:3b   — 2GB RAM, fast, good quality
      qwen2.5:7b    — 5GB RAM, better quality, slower
      llama3.1:8b   — 5GB RAM, best quality for local
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "openai package required for Ollama backend. "
            "Install with: pip install openai"
        )

    client = OpenAI(
        base_url=f"{base_url.rstrip('/')}/v1",
        api_key="ollama",  # Ollama doesn't need a real key
    )

    logger.debug("Calling Ollama model: %s", model)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system",  "content": system},
            {"role": "user",    "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return LLMResponse(
        text=response.choices[0].message.content,
        model=model,
        backend="ollama",
        input_tokens=response.usage.prompt_tokens if response.usage else None,
        output_tokens=response.usage.completion_tokens if response.usage else None,
    )


# ─── Claude API backend ───────────────────────────────────────────────────────

def _call_claude(
    system: str,
    user: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> LLMResponse:
    """
    Call the Anthropic Claude API.

    Free credit: Anthropic gives $5 on signup.
    At claude-haiku-4-5 pricing (~$0.001/query), that's ~5,000 free queries.

    Models (cheapest to most capable):
      claude-haiku-4-5    — fastest, cheapest, good for demos
      claude-sonnet-4-6   — best quality/cost balance for production

    Args:
        system:      System prompt (grounding rules)
        user:        User message (XML context + question)
        model:       Claude model string
        api_key:     Anthropic API key from ANTHROPIC_API_KEY env var
        temperature: 0.0 for grounded factual generation
        max_tokens:  Max output tokens (1024 is plenty for a cited answer)
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError(
            "anthropic package required for Claude backend. "
            "Install with: pip install anthropic"
        )

    client = anthropic.Anthropic(api_key=api_key)
    logger.debug("Calling Claude model: %s", model)

    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": user}],
    )

    return LLMResponse(
        text=message.content[0].text,
        model=model,
        backend="claude",
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
    )


# ─── Groq API backend ───────────────────────────────────────────────────────

def _call_groq(
    system: str,
    user: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> LLMResponse:
    """
    Call the Groq API for extremely fast generation using open models.
    """
    try:
        from groq import Groq
    except ImportError:
        raise ImportError(
            "groq package required for Groq backend. "
            "Install with: pip install groq"
        )

    client = Groq(api_key=api_key)
    logger.debug("Calling Groq model: %s", model)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return LLMResponse(
        text=response.choices[0].message.content,
        model=model,
        backend="groq",
        input_tokens=response.usage.prompt_tokens if response.usage else None,
        output_tokens=response.usage.completion_tokens if response.usage else None,
    )


# ─── Public interface ─────────────────────────────────────────────────────────

def generate(
    system: str,
    user: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    backend: Optional[str] = None,
) -> LLMResponse:
    """
    Generate a response using the configured LLM backend.

    All configuration comes from environment variables so the same code
    works in dev (Ollama) and production (Claude API) without changes.

    Args:
        system:      System prompt from prompt.build_prompt()["system"]
        user:        User message from prompt.build_prompt()["user"]
        temperature: 0.0 = deterministic (right for grounded RAG)
                     0.1-0.3 = slight variation in phrasing (acceptable)
                     >0.5 = starts hallucinating — never use for RAG
        max_tokens:  Maximum answer length in tokens (1024 = ~750 words)
        backend:     Override env var ("ollama" or "claude"). Usually None.

    Returns:
        LLMResponse with .text (the answer) and metadata.

    Raises:
        ValueError: if LLM_BACKEND is set to an unknown value
        RuntimeError: if Ollama is not running / Claude key is missing
    """
    backend = backend or os.environ.get("LLM_BACKEND", "ollama").lower()

    if backend == "ollama":
        model    = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        return _call_ollama(system, user, model, base_url, temperature, max_tokens)

    elif backend == "claude":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Add it to your .env file.\n"
                "Get a free key (with $5 credit) at: https://console.anthropic.com"
            )
        model = os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5")
        return _call_claude(system, user, model, api_key, temperature, max_tokens)

    elif backend == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Add it to your .env file.\n"
                "Get a free key at: https://console.groq.com/"
            )
        model = os.environ.get("GROQ_MODEL", "llama3-70b-8192")
        return _call_groq(system, user, model, api_key, temperature, max_tokens)

    else:
        raise ValueError(
            f"Unknown LLM_BACKEND: '{backend}'. "
            "Set LLM_BACKEND=ollama, claude, or groq in your .env"
        )