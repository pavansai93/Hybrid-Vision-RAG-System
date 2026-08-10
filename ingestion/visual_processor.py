"""
Visual processor — takes cropped image/table blocks from parser.py and
generates rich text descriptions via Groq's free-tier vision API
(Llama 3.2 90B Vision). This description is what gets embedded (not the
image itself), so retrieval stays a normal text-embedding lookup — the
image is just attached as metadata for display.

Cost control: we send only the small cropped region (already cropped in
parser.py), never the full page. This is the key difference from the
client's existing page-as-image approach.

Requires: GROQ_API_KEY env var (free key from https://console.groq.com/keys,
no credit card needed).

Note: Groq's vision model names occasionally change as they roll new
versions in/out. Current model (as of Aug 2026): qwen/qwen3.6-27b.
If MODEL_NAME below 404s, check current vision-capable models at
https://console.groq.com/docs/vision and update it.
"""

import os
import time
import base64
from groq import Groq
import httpx

_client = None
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2  # doubles each retry: 2s, 4s, 8s

CAPTION_PROMPT = """Describe this image in detail for a search index. If it's a chart or graph, state the type, axes, key values/trends, and any labeled data points. If it's a diagram, describe the components and relationships shown. If it's a photo, describe the relevant content. Be factual and specific — this description will be used to retrieve this image later based on user questions about its content. Do not add commentary, just the description."""

MODEL_NAME = "qwen/qwen3.6-27b"  # free tier, vision-capable


def get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable not set")
        _client = Groq(api_key=api_key)
    return _client


def _call_with_retries(fn, max_retries: int = MAX_RETRIES):
    """
    Retries a Groq API call on transient errors (timeouts, connection
    issues, rate limits) with exponential backoff. Re-raises the last
    error if all retries are exhausted, so the caller's own try/except
    (in process_visual_blocks) still handles a genuine failure.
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
            if "429" in str(e) or "rate" in str(e).lower():
                last_error = e
                wait = RETRY_BACKOFF_SECONDS * (2 ** attempt)
                print(f"[warn] rate limited, retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
            else:
                raise
    raise last_error


def caption_image(image_path: str, block_type: str = "image") -> str:
    """
    Send a cropped image to Groq's vision endpoint and return a
    detailed text description suitable for embedding.
    """
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    prompt = CAPTION_PROMPT
    if block_type == "table":
        prompt += " This is a table — also transcribe its structure (rows/columns) as part of the description."

    client = get_client()
    response = _call_with_retries(
        lambda: client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                ],
            }],
            max_completion_tokens=500,
        )
    )
    return response.choices[0].message.content.strip()


def process_visual_blocks(blocks: list, cache: dict | None = None) -> list:
    """
    Takes a list of PageBlock objects (from parser.py), and for every
    table/image block, generates a caption and stores it in block.text
    (tables already have a markdown table in .text — caption gets appended).

    `cache` is an optional dict (e.g. loaded from disk/Redis) keyed by
    image_path, to avoid re-captioning the same crop across runs.
    """
    cache = cache if cache is not None else {}

    for block in blocks:
        if block.block_type not in ("table", "image"):
            continue

        if block.image_path in cache:
            caption = cache[block.image_path]
        else:
            try:
                caption = caption_image(block.image_path, block.block_type)
                cache[block.image_path] = caption
            except Exception as e:
                print(f"[warn] captioning failed for {block.image_path}: {e}")
                caption = ""

        if block.block_type == "table" and block.text:
            block.text = f"{block.text}\n\nDescription: {caption}"
        else:
            block.text = caption

    return blocks


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python visual_processor.py <path_to_cropped_image>")
        sys.exit(1)

    print(caption_image(sys.argv[1]))