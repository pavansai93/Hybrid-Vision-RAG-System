"""
Unit tests for llm_provider.py — verifies the correct client type and
model name are returned for each configured provider. Uses subprocess
isolation for each test (not monkeypatching config in-process), because
`from config import LLM_PROVIDER` snapshots the value at import time —
changing config.LLM_PROVIDER after import doesn't affect an
already-imported llm_provider module. That's real Python import
behavior, not a bug, and it's also exactly how this gets used in
practice: someone edits config.py once, then runs a fresh command.

Run: pytest tests/test_llm_provider.py -v
"""

import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# Matches the LLM_PROVIDER line regardless of its CURRENT value — a
# real bug was caught here: the original version searched for the
# exact text 'LLM_PROVIDER = "groq"' to replace, which silently did
# NOTHING once someone's real config.py had already been switched to
# "ollama" (exactly what happens after actually testing the Ollama
# integration, not a hypothetical). All three tests below then quietly
# tested "ollama" three times over, regardless of which provider they
# claimed to be checking — no error, just a wrong result. A regex that
# matches the line no matter its current value fixes this permanently.
LLM_PROVIDER_LINE_RE = re.compile(r'LLM_PROVIDER = "[^"]*"')


def _run_with_provider(provider: str, extra_env: dict | None = None) -> str:
    """Runs a fresh Python process with config.py's LLM_PROVIDER
    temporarily set, and returns what get_llm_client() produced —
    isolates each test from the others and matches real usage."""
    config_path = PROJECT_ROOT / "config.py"
    original = config_path.read_text()

    try:
        patched = LLM_PROVIDER_LINE_RE.sub(f'LLM_PROVIDER = "{provider}"', original, count=1)
        config_path.write_text(patched)

        env = {"PATH": "/usr/bin:/bin"}
        if extra_env:
            env.update(extra_env)

        result = subprocess.run(
            [sys.executable, "-c",
             "import llm_provider; c, m = llm_provider.get_llm_client(); "
             "print(type(c).__name__); print(m); "
             "print(getattr(c, 'base_url', 'n/a'))"],
            cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, env=env, timeout=15,
        )
        return result.stdout, result.stderr
    finally:
        config_path.write_text(original)  # always restore, even if the test fails


def test_ollama_provider_returns_openai_client_with_correct_model():
    import config
    stdout, stderr = _run_with_provider("ollama")
    assert "OpenAI" in stdout, f"expected OpenAI client, got stdout={stdout!r} stderr={stderr!r}"
    # Checked dynamically against config.OLLAMA_MODEL, not a hardcoded
    # string — a real staleness bug happened here: this used to hardcode
    # "qwen2.5vl:7b" specifically, which broke the moment OLLAMA_MODEL
    # was deliberately changed to a custom Modelfile-based model
    # ("qwen2.5vl-8k") to fix a real context-window overflow. The CODE
    # was correct; the test's fixed expectation just hadn't caught up.
    assert config.OLLAMA_MODEL in stdout
    assert "11434" in stdout  # Ollama's default local port


def test_groq_provider_returns_groq_client_with_correct_model():
    stdout, stderr = _run_with_provider("groq", extra_env={"GROQ_API_KEY": "fake_key_for_test"})
    assert "Groq" in stdout, f"expected Groq client, got stdout={stdout!r} stderr={stderr!r}"
    assert "qwen/qwen3.6-27b" in stdout


def test_groq_provider_without_api_key_raises_clear_error():
    stdout, stderr = _run_with_provider("groq")  # deliberately no GROQ_API_KEY
    assert "GROQ_API_KEY" in stderr


# ---- max_tokens_kwarg — the real bug this whole integration surfaced ----
# Groq requires max_completion_tokens specifically (it deprecated bare
# max_tokens). Ollama's documented OpenAI-compatibility fields list
# max_tokens, NOT max_completion_tokens (support for the latter was an
# open, unresolved Ollama GitHub feature request as of when this was
# written) — sending the wrong name risks it being silently ignored,
# falling back to Ollama's own default output length instead of what
# was actually requested. Found and fixed before ever being run against
# a real Ollama server, not after a real failure.
#
# Tested via direct attribute mutation on the already-imported
# llm_provider module (not subprocess isolation like the tests above) —
# this works correctly here because max_tokens_kwarg() reads the
# LLM_PROVIDER name from its own module's global namespace at CALL
# time, not at import time; mutating llm_provider.LLM_PROVIDER directly
# changes exactly what that lookup returns on the next call.

def test_max_tokens_kwarg_groq_uses_max_completion_tokens():
    import llm_provider
    original = llm_provider.LLM_PROVIDER
    try:
        llm_provider.LLM_PROVIDER = "groq"
        assert llm_provider.max_tokens_kwarg(500) == {"max_completion_tokens": 500}
    finally:
        llm_provider.LLM_PROVIDER = original


def test_max_tokens_kwarg_ollama_uses_max_tokens():
    import llm_provider
    original = llm_provider.LLM_PROVIDER
    try:
        llm_provider.LLM_PROVIDER = "ollama"
        assert llm_provider.max_tokens_kwarg(500) == {"max_tokens": 500}
    finally:
        llm_provider.LLM_PROVIDER = original


def test_max_tokens_kwarg_respects_the_requested_value():
    import llm_provider
    original = llm_provider.LLM_PROVIDER
    try:
        llm_provider.LLM_PROVIDER = "groq"
        assert llm_provider.max_tokens_kwarg(1500) == {"max_completion_tokens": 1500}
        llm_provider.LLM_PROVIDER = "ollama"
        assert llm_provider.max_tokens_kwarg(1500) == {"max_tokens": 1500}
    finally:
        llm_provider.LLM_PROVIDER = original