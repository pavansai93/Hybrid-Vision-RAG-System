"""
Visual processor — takes cropped image/table blocks from parser.py and
generates rich text descriptions via a vision-capable LLM. This
description is what gets embedded (not the image itself), so retrieval
stays a normal text-embedding lookup — the image is just attached as
metadata for display.

Cost control: we send only the small cropped region (already cropped in
parser.py), never the full page. This is the key difference from the
client's existing page-as-image approach.

Provider (Groq or local Ollama) is decided in ONE place —
llm_provider.py, controlled by config.LLM_PROVIDER. Change that one
value to switch every captioning call over; nothing in this file needs
to know or care which provider is actually running.

Requires (Groq): GROQ_API_KEY env var (free key from
https://console.groq.com/keys, no credit card needed).
Requires (Ollama): Ollama running locally with the configured vision
model pulled (see config.py's OLLAMA_MODEL).
"""

import sys
import time
import base64
import httpx
from pathlib import Path
from dotenv import load_dotenv

# Ensures project root is importable regardless of how this file is run
# (directly as a script, via -m, or imported from elsewhere) — same fix
# pattern as the earlier relative-crops-path bug: don't rely on the
# caller's working directory being right.
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_provider import get_llm_client, max_tokens_kwarg
from text_cleanup import clean_llm_text

load_dotenv(Path(__file__).parent.parent / ".env")

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2  # doubles each retry: 2s, 4s, 8s

CAPTION_PROMPT = """Describe this image in detail for a search index. If it's a chart or graph, state the type, axes, key values/trends, and any labeled data points. If it's a diagram, describe the components and relationships shown. If it's a photo, describe the relevant content. Be factual and specific — this description will be used to retrieve this image later based on user questions about its content. Do not add commentary, just the description."""


def _is_retryable_error(e: Exception) -> bool:
    """
    Decides whether an error is transient (worth retrying) vs a real
    failure (should surface immediately). Checks the actual HTTP status
    code first when the SDK exposes one (more reliable than text
    matching), then falls back to checking the error message for known
    transient indicators.

    Gap this closes: the original version only matched "429" or "rate"
    in the error text — a real Groq 503 "currently over capacity" error
    (hit during actual use, not hypothetical) matched neither and was
    never retried, even though it's exactly the kind of transient,
    worth-retrying failure this function exists for.
    """
    status_code = getattr(e, "status_code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True
    text = str(e).lower()
    return any(s in text for s in ["429", "rate limit", "503", "capacity", "overloaded", "unavailable", "server_error", "internal_server_error"])


def _call_with_retries(fn, max_retries: int = MAX_RETRIES):
    """
    Retries a Groq API call on transient errors (timeouts, connection
    issues, rate limits, server overload) with exponential backoff.
    Re-raises the last error if all retries are exhausted, so the
    caller's own try/except (in process_visual_blocks) still handles a
    genuine failure.
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            return fn()
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            last_error = e
            wait = RETRY_BACKOFF_SECONDS * (2 ** attempt)
            print(f"[warn] network error ({e.__class__.__name__}), retrying in {wait}s "
                  f"(attempt {attempt + 1}/{max_retries})")
            time.sleep(wait)
        except Exception as e:
            if _is_retryable_error(e):
                last_error = e
                wait = RETRY_BACKOFF_SECONDS * (2 ** attempt)
                print(f"[warn] transient error ({e.__class__.__name__}), retrying in {wait}s "
                      f"(attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
            else:
                raise
    raise last_error


def caption_image(image_path: str, block_type: str = "image") -> str:
    """
    Send a cropped image to Groq's vision endpoint and return a
    detailed text description suitable for embedding.

    Cleans the model's raw output through clean_llm_text() before
    returning it — Qwen is a reasoning model and can emit a <think>
    block here same as it does during answer generation. Confirmed in
    real use: a raw, unstripped <think> block leaked straight into a
    STORED caption, corrupting that block's searchable text for both
    BM25 and BGE (whatever's in the caption is what gets indexed).
    Empty-string fallback is deliberate: if a caption fails entirely,
    an empty caption is a safe degrade for a table (it still has its
    markdown data to fall back on). For a pure image with no caption at
    all, this does mean the block becomes unfindable by text-based
    retrieval — a real, known gap without a caption to search against
    (see retrieval/hybrid_retriever.py's module docstring for the
    tradeoff behind not maintaining a separate image-embedding channel
    to cover this case).
    """
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    prompt = CAPTION_PROMPT
    if block_type == "table":
        prompt += " This is a table — also transcribe its structure (rows/columns) as part of the description."

    client, model = get_llm_client()
    response = _call_with_retries(
        lambda: client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                ],
            }],
            **max_tokens_kwarg(500),
        )
    )
    raw_caption = response.choices[0].message.content.strip()
    return clean_llm_text(raw_caption, fallback="")


def process_visual_blocks(blocks: list, cache: dict | None = None, on_new_caption=None) -> list:
    """
    Takes a list of PageBlock objects (from parser.py) and generates a
    caption for IMAGE blocks only, storing it in block.text.

    Table blocks are deliberately NOT captioned — Docling already
    extracts the real markdown table into block.text, which is precise
    and complete on its own (the actual numbers, not an AI's
    description of them). A caption there was always just a bonus
    description glued on top, never load-bearing for retrieval or
    accuracy — cutting it removes a real Groq API call per table with
    effectively no downside, a genuine cost saving for a
    resource-constrained deployment.

    Pure images (charts, diagrams, photos with no accompanying table)
    still get captioned by default — for those, this is currently the
    ONLY path to retrieval at all (see retrieval/hybrid_retriever.py's
    module docstring: no separate image-embedding channel is
    maintained, by deliberate choice). If captioning fails for an image
    block AND it has no native document caption either, it becomes
    genuinely unfindable by any text search — not degraded, absent.
    That's an accepted, documented tradeoff, not an oversight.

    EXCEPT: if parser.py already found a real, author-written caption
    sitting next to this image ("Figure 3: ...") — block.needs_caption
    will be False, and this function skips the LLM call for it entirely,
    using that native text as-is. Real API-call savings, not a
    theoretical one: on a typical academic-paper-style document, a
    meaningful fraction of figures follow this convention.

    `cache` is an optional dict (e.g. loaded from disk/Redis) keyed by
    image_path, to avoid re-captioning the same crop across runs.

    `on_new_caption`: optional callback(cache: dict) called immediately
    after each NEW caption is added to the cache (not for cache hits —
    nothing changed there). Lets the caller (ingest.py) persist the
    cache to disk incrementally, so a long run (e.g. 200+ images) that
    gets interrupted partway through doesn't lose everything captioned
    so far — only whatever was in flight at the moment of interruption.
    """
    cache = cache if cache is not None else {}

    for block in blocks:
        if block.block_type == "table":
            continue  # markdown table from Docling is already complete text — no caption needed

        if block.block_type != "image":
            continue

        if not block.needs_caption:
            continue  # native document caption already found nearby (see parser.py) — no LLM call needed

        if block.image_path in cache:
            caption = cache[block.image_path]
        else:
            try:
                caption = caption_image(block.image_path, block.block_type)
                cache[block.image_path] = caption
                if on_new_caption:
                    on_new_caption(cache)
            except Exception as e:
                print(f"[warn] captioning failed for {block.image_path}: {e}")
                caption = ""

        block.text = caption

    return blocks


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python visual_processor.py <path_to_cropped_image>")
        sys.exit(1)

    print(caption_image(sys.argv[1]))