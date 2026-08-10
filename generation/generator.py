"""
Generation step — takes retrieved blocks (from retrieval/hybrid_retriever.py)
and produces a final answer via Groq's free-tier API, attaching actual
images for any table/image block that made it into context (not just the
caption text).

This is what makes the "vision" in vision RAG show up in the final answer:
if a chart is the best-matching evidence for a question, the model sees
the actual chart image, not just a text description of it.

Requires: GROQ_API_KEY env var (free key from https://console.groq.com/keys,
no credit card needed).

Note: current model (as of Aug 2026): qwen/qwen3.6-27b. If this 404s,
check https://console.groq.com/docs/vision for the current vision model.
"""

import os
import re
import time
import base64
from pathlib import Path
from groq import Groq
import httpx

from retrieval.hybrid_retriever import hybrid_search

_client = None
MODEL_NAME = "qwen/qwen3.6-27b"  # free tier, vision-capable
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2  # doubles each retry: 2s, 4s, 8s

SYSTEM_PROMPT = """You are answering questions about a document using retrieved excerpts below.
Some excerpts are plain text, some are tables (given as markdown), and some are
images (given as actual images with a caption). Use all of them together to
answer accurately. Cite which page each piece of evidence came from. If the
retrieved excerpts don't contain the answer, say so directly rather than
guessing."""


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
    error if all retries are exhausted, so real failures still surface.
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
            # Rate limit errors from Groq surface as generic API errors with
            # a 429 status — check for that specifically and back off too.
            if "429" in str(e) or "rate" in str(e).lower():
                last_error = e
                wait = RETRY_BACKOFF_SECONDS * (2 ** attempt)
                print(f"[warn] rate limited, retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
            else:
                raise  # not a transient error -> fail immediately, don't mask real bugs
    raise last_error


def _image_url_part(image_path: str) -> dict:
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def build_context_parts(retrieved: list) -> list:
    """
    Turns retrieved rows into Groq multimodal message content parts:
      - text/table blocks -> a text part with page number + content
      - image blocks -> a text label + the actual image, so the model sees it directly

    Groq caps requests at 5 images max — if more than 5 visual blocks are
    retrieved, only the top 5 (by existing rank) get their image attached;
    the rest still contribute their caption as plain text.
    """
    parts = []
    images_used = 0
    MAX_IMAGES = 5

    for r in retrieved:
        header = f"[Page {r['page_num']}, type={r['block_type']}, block_id={r['block_id']}]"
        is_visual = r["block_type"] in ("image", "table") and r.get("image_path") and Path(r["image_path"]).exists()

        if is_visual and images_used < MAX_IMAGES:
            label = f"Caption: {r['content']}" if r["block_type"] == "image" else r["content"]
            parts.append({"type": "text", "text": f"{header}\n{label}"})
            parts.append(_image_url_part(r["image_path"]))
            images_used += 1
        else:
            parts.append({"type": "text", "text": f"{header}\n{r['content']}"})
    return parts


def answer_question(query: str, doc_id: str | None = None, top_k: int = 6) -> dict:
    """
    Full RAG answer: retrieve -> build multimodal context -> generate.

    Returns {"answer": str, "sources": list of block_ids used}
    """
    retrieved = hybrid_search(query, doc_id=doc_id, top_k=top_k)
    if not retrieved:
        return {"answer": "No relevant content found for this query.", "sources": []}

    context_parts = build_context_parts(retrieved)
    context_parts.append({"type": "text", "text": f"\nQuestion: {query}"})

    client = get_client()
    response = _call_with_retries(
        lambda: client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": context_parts},
            ],
            max_completion_tokens=1000,
        )
    )

    raw_answer = response.choices[0].message.content.strip()
    clean_answer = THINK_TAG_RE.sub("", raw_answer).strip()

    return {
        "answer": clean_answer,
        "sources": [r["block_id"] for r in retrieved],
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m generation.generator '<query>' [doc_id]")
        sys.exit(1)
    q = sys.argv[1]
    d = sys.argv[2] if len(sys.argv) > 2 else None

    result = answer_question(q, doc_id=d)
    print("\n=== ANSWER ===")
    print(result["answer"])
    print("\n=== SOURCES ===")
    for s in result["sources"]:
        print(f"  {s}")