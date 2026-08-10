"""
Unit tests for generation/generator.py — covers pure logic and the
retry mechanism (with actual sleeping mocked out so tests run instantly).
Does NOT call the real Groq API — that's covered by tests/eval.py against
the live pipeline.

Run: pytest tests/test_generator.py -v
"""

import time
from pathlib import Path

import httpx
import pytest

from generation.generator import (
    THINK_TAG_RE,
    _call_with_retries,
    build_context_parts,
)


# ---- THINK_TAG_RE stripping ----

def test_think_tag_stripped():
    raw = "<think>\nsome internal reasoning\nmore reasoning\n</think>\nThe actual answer."
    cleaned = THINK_TAG_RE.sub("", raw).strip()
    assert cleaned == "The actual answer."


def test_think_tag_absent_leaves_text_unchanged():
    raw = "Just a normal answer, no reasoning trace."
    cleaned = THINK_TAG_RE.sub("", raw).strip()
    assert cleaned == raw


def test_think_tag_multiple_blocks_all_stripped():
    raw = "<think>a</think>Answer part 1. <think>b</think>Answer part 2."
    cleaned = THINK_TAG_RE.sub("", raw).strip()
    assert "<think>" not in cleaned
    assert "Answer part 1." in cleaned
    assert "Answer part 2." in cleaned


# ---- _call_with_retries ----

def test_retries_succeeds_after_transient_failures(monkeypatch):
    """Should retry on timeout and succeed once the underlying call stops failing."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)  # don't actually wait in tests

    call_count = {"n": 0}

    def flaky():
        call_count["n"] += 1
        if call_count["n"] < 3:
            raise httpx.ConnectError("simulated connection failure")
        return "success"

    result = _call_with_retries(flaky, max_retries=5)
    assert result == "success"
    assert call_count["n"] == 3


def test_retries_exhausted_raises_last_error(monkeypatch):
    """Should give up and re-raise after max_retries, not retry forever."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    def always_fails():
        raise httpx.TimeoutException("simulated timeout")

    with pytest.raises(httpx.TimeoutException):
        _call_with_retries(always_fails, max_retries=3)


def test_non_transient_error_raised_immediately_without_retry(monkeypatch):
    """A genuine bug (e.g. bad request) should NOT be retried/masked —
    only network/rate-limit errors should trigger a retry."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    call_count = {"n": 0}

    def raises_value_error():
        call_count["n"] += 1
        raise ValueError("this is a real bug, not a network issue")

    with pytest.raises(ValueError):
        _call_with_retries(raises_value_error, max_retries=5)
    assert call_count["n"] == 1  # must NOT have retried


def test_rate_limit_error_is_retried(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    call_count = {"n": 0}

    def rate_limited_then_ok():
        call_count["n"] += 1
        if call_count["n"] < 2:
            raise Exception("429 rate limit exceeded")
        return "ok"

    result = _call_with_retries(rate_limited_then_ok, max_retries=5)
    assert result == "ok"
    assert call_count["n"] == 2


# ---- build_context_parts (image cap logic) ----

def test_build_context_parts_caps_at_five_images(tmp_path):
    """Groq caps requests at 5 images — extras must still contribute as
    text-only, not be silently dropped or cause an error."""
    # create 7 tiny dummy PNG files (content doesn't matter for this test)
    dummy_png_bytes = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108020000009077"
        "3df8000000097048597300000b1300000b1301009a9c1800000012494441"
        "5478da6360606060000000050001a5f645400000000049454e44ae426082"
    )
    retrieved = []
    for i in range(7):
        img_path = tmp_path / f"crop_{i}.png"
        img_path.write_bytes(dummy_png_bytes)
        retrieved.append({
            "block_id": f"block_{i}",
            "page_num": 1,
            "block_type": "image",
            "content": f"caption {i}",
            "image_path": str(img_path),
        })

    parts = build_context_parts(retrieved)

    image_parts = [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
    assert len(image_parts) == 5  # capped, not 7


def test_build_context_parts_missing_image_falls_back_to_text_only():
    """If image_path doesn't exist on disk, block should still contribute
    its text content rather than crashing."""
    retrieved = [{
        "block_id": "block_1",
        "page_num": 1,
        "block_type": "image",
        "content": "a caption with no backing file",
        "image_path": "/nonexistent/path.png",
    }]
    parts = build_context_parts(retrieved)
    image_parts = [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
    assert len(image_parts) == 0
    text_parts = [p for p in parts if isinstance(p, dict) and p.get("type") == "text"]
    assert any("a caption with no backing file" in p["text"] for p in text_parts)