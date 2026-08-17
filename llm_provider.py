"""
Shared LLM client + model selection — the ONE place that decides
whether captioning and generation talk to Groq or a local Ollama
model. Both ingestion/visual_processor.py and generation/generator.py
import get_llm_client() from here, instead of each independently
deciding — the same duplication mistake that already happened once
tonight (retry-backoff logic existed separately in both files, and a
real bug fix only made it into one of them) is exactly what this
avoids happening again for provider selection.

Switching providers everywhere: change config.LLM_PROVIDER, nothing
else. Both files pick up the change automatically.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import LLM_PROVIDER, GROQ_MODEL, OLLAMA_MODEL, OLLAMA_BASE_URL

_client = None


def get_llm_client():
    """
    Returns (client, model_name) for whichever provider is configured.

    Both Groq's SDK and Ollama (via the standard `openai` package
    pointed at its local OpenAI-compatible endpoint) expose the same
    `client.chat.completions.create(...)` call shape — so callers don't
    need any provider-specific branching beyond calling this function
    once, at the top.
    """
    global _client

    if LLM_PROVIDER == "ollama":
        if _client is None:
            from openai import OpenAI
            # Ollama doesn't check the API key at all, but the SDK
            # requires a non-empty string — "ollama" is the standard
            # placeholder value for this, not a real secret.
            _client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
        return _client, OLLAMA_MODEL

    # default: Groq
    if _client is None:
        import os
        from groq import Groq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable not set")
        _client = Groq(api_key=api_key)
    return _client, GROQ_MODEL


def max_tokens_kwarg(n: int) -> dict:
    """
    Groq specifically requires `max_completion_tokens` (it deprecated
    bare `max_tokens`). Ollama's OpenAI-compatibility layer documents
    `max_tokens` as the supported field — `max_completion_tokens`
    support there is unconfirmed (an open Ollama GitHub issue, as of
    this writing, specifically requests adding it). Sending the wrong
    name risks it being silently ignored, falling back to Ollama's own
    default output length instead of what was actually asked for — a
    real, hard-to-notice failure mode, not a hypothetical one. This
    returns the correctly-named kwarg for whichever provider is active,
    so call sites never need their own if/else for this.
    """
    if LLM_PROVIDER == "ollama":
        return {"max_tokens": n}
    return {"max_completion_tokens": n}