"""
Shared text-cleaning for any raw text coming back from a reasoning-
capable Groq model (Qwen 3.6) — strips its <think> reasoning trace
before the text is used anywhere else, whether that's a caption or a
generated answer.

Why this lives in its own shared file instead of being duplicated per
file: it WAS only in generation/generator.py for a while, fixing the
leak there — but ingestion/visual_processor.py's caption_image() never
got the same fix, since nobody remembered to copy it over. Confirmed
in real use: a raw <think> block leaked straight into a STORED caption
during actual ingestion, corrupting that block's searchable text (both
BM25 and BGE embed whatever's in the caption — garbage in, garbage
findable). One shared function, imported everywhere this problem can
occur, closes that gap for good — the same duplication mistake that
already caused pain once with the retry-backoff logic.
"""

import re

THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean_llm_text(raw_text: str, fallback: str = "") -> str:
    """
    Strips a model's <think> reasoning trace from its raw output.

    THINK_TAG_RE only matches a COMPLETE <think>...</think> pair. If a
    response gets cut off by a token limit while still inside the
    thinking block, there's no closing tag to match — this handles that
    case too: any dangling, unclosed <think> and everything after it is
    unfinished reasoning by definition, and gets dropped along with it.

    `fallback` is returned if cleaning leaves nothing usable at all.
    Callers should pass something appropriate to what this text is
    FOR — an answer shown directly to a user needs a different
    fallback than a caption that just gets embedded and stored.
    """
    clean = THINK_TAG_RE.sub("", raw_text).strip()
    if "<think>" in clean:
        clean = clean.split("<think>")[0].strip()
    if not clean:
        clean = fallback
    return clean