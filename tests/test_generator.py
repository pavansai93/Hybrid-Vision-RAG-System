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
    _call_with_retries,
    _condense_query,
    _truncate_content,
    build_context_parts,
)
from text_cleanup import THINK_TAG_RE, clean_llm_text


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


# ---- clean_llm_text (shared cleaning function, imported from text_cleanup.py) ----
# This function is now shared between generator.py (answer cleaning) and
# visual_processor.py (caption cleaning) — see text_cleanup.py's
# docstring for why that consolidation happened (a real caption leak
# bug was found because the fix only ever lived in one of the two files).

ANSWER_FALLBACK = "I wasn't able to finish forming an answer that time — could you try asking again?"


def test_clean_answer_normal_complete_response():
    raw = "<think>some reasoning</think>\nEngineering headcount grew from 12 to 18."
    assert clean_llm_text(raw, fallback=ANSWER_FALLBACK) == "Engineering headcount grew from 12 to 18."


def test_clean_answer_no_think_tag_at_all():
    raw = "Engineering headcount grew from 12 to 18."
    assert clean_llm_text(raw, fallback=ANSWER_FALLBACK) == raw


def test_clean_answer_truncated_mid_thinking_falls_back_gracefully():
    """The exact real-world failure this function exists to fix: the
    model got cut off by the token limit while still inside <think>,
    with no closing tag and never reaching a real answer. Must NOT leak
    the raw reasoning — should fall back to a plain message instead."""
    raw = (
        "<think>\nThe user wants to know how the engineering headcount "
        "changed based on the document. I need to look for information "
        "about Engineering and Headcount. Let me re-check whether there "
        "are one or two image blocks in the retrieved content..."
    )  # no closing </think> - this is the actual shape of the real failure
    cleaned = clean_llm_text(raw, fallback=ANSWER_FALLBACK)
    assert "<think>" not in cleaned
    assert "reasoning" not in cleaned.lower()  # none of the raw thinking should leak through
    assert cleaned == ANSWER_FALLBACK


def test_clean_answer_truncated_with_partial_answer_before_think_reopens():
    """If SOME real answer text existed before a dangling <think> (an
    unusual but possible shape), that leading text should be kept —
    only content from the unclosed <think> onward is unfinished
    reasoning and gets dropped."""
    raw = "Engineering grew steadily. <think>let me double check this number"
    assert clean_llm_text(raw, fallback=ANSWER_FALLBACK) == "Engineering grew steadily."


def test_clean_caption_truncated_leak_cleans_to_empty_not_fallback_text():
    """The actual real-world bug this consolidation fixes: a caption
    (not an answer) that's entirely unfinished <think> reasoning, hit
    during real ingestion, leaked straight into stored, searchable
    text. Captions use an EMPTY fallback (not an answer-style message)
    since there's nothing meaningful to substitute — an empty string is
    the honest signal that captioning didn't produce usable text for
    this block, rather than inserting a fabricated placeholder."""
    raw = (
        "<think>\nThe user wants a detailed description of the provided "
        "image for a search index.\n**1. Analyz"
    )  # exact shape of the real leaked caption
    cleaned = clean_llm_text(raw, fallback="")
    assert cleaned == ""
    assert "<think>" not in cleaned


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


def test_503_over_capacity_error_is_retried(monkeypatch):
    """The exact real-world case that motivated broadening the retry
    condition: a Groq 503 'over capacity' error, hit during an actual
    ingestion run, matched neither the old "429"/"rate" text checks and
    was never retried until this fix."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    call_count = {"n": 0}

    def over_capacity_then_ok():
        call_count["n"] += 1
        if call_count["n"] < 2:
            raise Exception(
                "Error code: 503 - {'error': {'message': 'qwen/qwen3.6-27b is "
                "currently over capacity. Please try again and back off "
                "exponentially.', 'type': 'internal_server_error'}}"
            )
        return "ok"

    result = _call_with_retries(over_capacity_then_ok, max_retries=5)
    assert result == "ok"
    assert call_count["n"] == 2


def test_status_code_attribute_checked_when_present(monkeypatch):
    """Some SDK exceptions expose a real status_code attribute — that
    should be trusted even if the error message text doesn't contain
    any of the known keyword substrings."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    class SdkError(Exception):
        def __init__(self, status_code):
            super().__init__("some opaque error message with no useful keywords")
            self.status_code = status_code

    call_count = {"n": 0}

    def fails_with_502_then_ok():
        call_count["n"] += 1
        if call_count["n"] < 2:
            raise SdkError(status_code=502)
        return "ok"

    result = _call_with_retries(fails_with_502_then_ok, max_retries=5)
    assert result == "ok"


# ---- _condense_query (fallback paths only — real rewriting needs the live API) ----

def test_condense_query_no_history_returns_unchanged():
    """With no prior conversation, there's nothing to condense against —
    the original query should pass through untouched, and no API call
    should happen (empty history is checked before any client use)."""
    result = _condense_query("what about sales?", history=None)
    assert result == "what about sales?"


def test_condense_query_empty_list_returns_unchanged():
    result = _condense_query("what about sales?", history=[])
    assert result == "what about sales?"


def test_condense_query_history_with_no_content_returns_unchanged():
    """Malformed history entries (missing 'content') shouldn't crash —
    should fall back to the original query."""
    history = [{"role": "user"}, {"role": "assistant"}]  # no "content" key
    result = _condense_query("what about sales?", history=history)
    assert result == "what about sales?"


def test_condense_query_truncated_think_leak_falls_back_to_original_query():
    """The actual real-world bug this test guards against: a condensing
    call that gets cut off mid-<think> (a reasoning model, tight token
    budget) used to leak raw, unclosed reasoning text through as the
    'rewritten' search query — corrupting retrieval for that turn
    SILENTLY, with no visible error. A real test session showed several
    answers that were clearly about the wrong topic, traced back to
    exactly this. Confirms the fix: clean_llm_text's fallback for
    condensing must be the ORIGINAL query, not a generic message — a
    corrupted rewrite should never be worse than just using what the
    user actually typed."""
    from text_cleanup import clean_llm_text

    raw_truncated = (
        "<think>\nThe user is asking about EM/F1 scores. Let me look at "
        "the history to see if this relates to"
    )  # no closing </think> - the actual shape of the real failure
    original_query = "What is the EM/F1 score of the BERT model for 2-hop document retrieval?"

    result = clean_llm_text(raw_truncated, fallback=original_query)

    assert result == original_query
    assert "<think>" not in result
    assert "Let me look at" not in result  # none of the raw reasoning should leak through


# ---- _truncate_content (caps prompt size on dense real documents) ----

def test_truncate_content_short_text_unchanged():
    short = "a short caption"
    assert _truncate_content(short, block_type="text") == short


def test_truncate_content_long_text_gets_capped():
    """The actual real-world fix: a dense academic paper's long
    paragraphs / wide tables pushed a real request to 9152 tokens
    against Groq's 8000 TPM cap, even with the image cap already in
    place — because individual block content had no length limit at
    all until this fix."""
    long_text = "x" * 2000
    truncated = _truncate_content(long_text, block_type="text", max_chars=600)
    assert len(truncated) < len(long_text)
    assert truncated.endswith("…[truncated]")


def test_truncate_content_respects_custom_max_chars():
    text = "y" * 1000
    truncated = _truncate_content(text, block_type="text", max_chars=100)
    assert len(truncated) <= 100 + len(" …[truncated]")


def test_truncate_content_never_cuts_table_data():
    """The critical fix: a valid concern raised after the first version
    of this function — blind truncation could cut off the exact number
    a question needs, especially in a wide table. Table content is
    TWO things glued together (see visual_processor.py): the precise
    markdown table (Docling-generated, exact numbers) plus an appended
    AI-written caption. Only the caption may ever be trimmed — the
    table itself must survive completely intact, no matter how long
    the combined content is."""
    table_data = (
        "| Models | Overall | 2 | 3 | 4 |\n"
        "| BERT | 30.1/69.5 | 5.6/57.6 | 0.6/52.6 | 11.2/59.1 |\n"
        "| Oracle | 50.9/81.7 | 28.1/79.1 | 26.2/82.2 | 34.0/80.6 |"
    )
    long_caption = "This table shows document retrieval performance. " * 30
    full_content = table_data + "\n\nDescription: " + long_caption

    cleaned = _truncate_content(full_content, block_type="table", max_chars=200)

    assert table_data in cleaned, "table data must NEVER be cut, regardless of max_chars"
    assert len(cleaned) < len(full_content)  # but the caption portion still shrank


def test_truncate_content_table_with_no_caption_stays_fully_intact():
    """A table block with no caption at all (e.g. captioning failed for
    that block) has nothing to trim — must be returned completely
    unchanged, not accidentally truncated as if it were plain text."""
    table_only = "| A | B |\n| 1 | 2 |\n" * 50  # deliberately long, no "Description:" marker
    result = _truncate_content(table_only, block_type="table", max_chars=50)
    assert result == table_only


def test_build_context_parts_truncates_long_block_content(tmp_path):
    """End-to-end check: a TEXT block with very long content should
    come out capped in the actual assembled prompt, not just in the
    helper function tested in isolation above."""
    retrieved = [{
        "block_id": "block_1",
        "page_num": 1,
        "block_type": "text",
        "content": "z" * 3000,  # simulates a dense academic paragraph
        "image_path": "",
    }]
    parts = build_context_parts(retrieved)
    text_part = parts[0]["text"]
    assert len(text_part) < 3000  # must be meaningfully shorter than the raw content
    assert "…[truncated]" in text_part


def test_build_context_parts_preserves_table_data_end_to_end(tmp_path):
    """Same end-to-end check as above, but for a TABLE block — the
    precise data must survive fully intact through the entire
    build_context_parts pipeline, not just in the isolated function."""
    table_data = "| Q1 | Q2 | Q3 | Q4 |\n| 12 | 14 | 15 | 18 |"
    long_caption = "Description: " + ("headcount grew steadily each quarter. " * 30)
    retrieved = [{
        "block_id": "block_1",
        "page_num": 1,
        "block_type": "table",
        "content": table_data + "\n\n" + long_caption,
        "image_path": "",
    }]
    parts = build_context_parts(retrieved)
    text_part = parts[0]["text"]
    assert table_data in text_part


# ---- build_context_parts (image cap logic) ----

def test_build_context_parts_respects_max_images_cap(tmp_path):
    """Extra images beyond the configured cap must still contribute as
    text-only, not be silently dropped or cause an error. Imports the
    cap from config.py rather than hardcoding it, so this test can't
    silently drift out of sync if the cap is ever tuned again (already
    happened once — 5 to 3 after a real Groq token-budget rejection)."""
    from config import MAX_IMAGES_PER_ANSWER

    # create more dummy images than the cap, so the excess is exercised
    dummy_png_bytes = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108020000009077"
        "3df8000000097048597300000b1300000b1301009a9c1800000012494441"
        "5478da6360606060000000050001a5f645400000000049454e44ae426082"
    )
    n_images = MAX_IMAGES_PER_ANSWER + 2
    retrieved = []
    for i in range(n_images):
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
    assert len(image_parts) == MAX_IMAGES_PER_ANSWER  # capped, not n_images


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