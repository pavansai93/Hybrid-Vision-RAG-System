"""
Generation step — takes retrieved blocks (from retrieval/hybrid_retriever.py)
and produces a final answer via a vision-capable LLM, attaching actual
images for any table/image block that made it into context (not just the
caption text).

This is what makes the "vision" in vision RAG show up in the final answer:
if a chart is the best-matching evidence for a question, the model sees
the actual chart image, not just a text description of it.

Provider (Groq or local Ollama) is decided in ONE place —
llm_provider.py, controlled by config.LLM_PROVIDER. Change that one
value to switch every generation call over; nothing in this file needs
to know or care which provider is actually running.

Requires (Groq): GROQ_API_KEY env var (free key from
https://console.groq.com/keys, no credit card needed).
Requires (Ollama): Ollama running locally with the configured vision
model pulled (see config.py's OLLAMA_MODEL).
"""

import sys
import time
import base64
from pathlib import Path
import httpx
from dotenv import load_dotenv

# Ensures project root is importable regardless of how this file is run.
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    MAX_IMAGES_PER_ANSWER, MAX_COMPLETION_TOKENS, MAX_CONTENT_CHARS_PER_BLOCK,
    GROQ_TPM_LIMIT, ESTIMATED_CHARS_PER_TOKEN, ESTIMATED_TOKENS_PER_IMAGE, PROMPT_OVERHEAD_TOKENS,
)
from llm_provider import get_llm_client, max_tokens_kwarg
from text_cleanup import THINK_TAG_RE, clean_llm_text

# Explicit path, not a bare load_dotenv() — a cwd-relative search silently
# fails to find .env if this is ever run from a different directory than
# expected (same class of bug as the old relative "./crops" path).
load_dotenv(Path(__file__).parent.parent / ".env")

from retrieval.hybrid_retriever import hybrid_search

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2  # doubles each retry: 2s, 4s, 8s

SYSTEM_PROMPT = """You are answering questions about a document using retrieved excerpts below.
Some excerpts are plain text, some are tables (given as markdown), and some are
images (given as actual images with a caption). Use all of them together to
answer accurately. Cite which page each piece of evidence came from. If the
retrieved excerpts don't contain the answer, say so directly rather than
guessing.

Keep any internal reasoning brief — a few sentences at most — before giving
your final answer. Do not reason at length."""

CONDENSE_PROMPT_TEMPLATE = """Given this conversation history and a follow-up question, rewrite the follow-up into a standalone question that includes all context needed to understand it on its own — without needing the earlier turns. If the follow-up is already standalone, return it unchanged. Answer with ONLY the rewritten question, nothing else. Do not reason at length — answer immediately.

Conversation history:
{history}

Follow-up question: {query}

Standalone question:"""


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
    Re-raises the last error if all retries are exhausted, so real
    failures still surface.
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
                raise  # not a transient error -> fail immediately, don't mask real bugs
    raise last_error


def _condense_query(query: str, history: list, max_turns: int = 3) -> str:
    """
    Rewrites a follow-up question into a standalone one using recent
    conversation history, so retrieval has something meaningful to search
    with. Without this, "what about sales?" after a question about
    engineering headcount would be searched on its own — with no idea
    it's still about headcount — and retrieval quality suffers badly.

    history: list of {"role": "user"|"assistant", "content": str} dicts,
    in chronological order (does NOT include the current query).
    Returns the query unchanged if history is empty (nothing to condense
    against) or if condensing fails for any reason — a safe fallback
    beats blocking the question entirely.
    """
    if not history:
        return query

    recent = history[-(max_turns * 2):]  # last few user/assistant turns
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in recent if m.get("content"))
    if not convo:
        return query

    prompt = CONDENSE_PROMPT_TEMPLATE.format(history=convo, query=query)

    try:
        client, model = get_llm_client()
        response = _call_with_retries(
            lambda: client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                # 120 was too tight for a reasoning model — if it started
                # "thinking" about the rewrite and ran out of budget before
                # closing its <think> block, the raw unclosed reasoning
                # text leaked through as the "rewritten query" (this
                # function used bare THINK_TAG_RE.sub() before, which only
                # strips a COMPLETE pair — an unclosed one passed straight
                # through untouched). Confirmed happening in real use: a
                # test session showed several answers that were clearly
                # about the WRONG topic, traced back to this exact gap —
                # search_query got corrupted for that turn, silently, with
                # no visible error anywhere.
                **max_tokens_kwarg(300),
            )
        )
        raw_rewritten = response.choices[0].message.content.strip()
        # Same shared cleanup as captions and final answers — handles a
        # complete <think>...</think> pair AND a truncated, unclosed one.
        # Fallback is the ORIGINAL query, not a canned message: if
        # condensing produced nothing usable, searching with the user's
        # actual question is still far better than searching with nothing.
        return clean_llm_text(raw_rewritten, fallback=query)
    except Exception as e:
        print(f"[warn] query condensing failed, using original question: {e}")
        return query


def _image_url_part(image_path: str) -> dict:
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


TABLE_CAPTION_MARKER = "\n\nDescription: "


def _truncate_content(text: str, block_type: str, max_chars: int = MAX_CONTENT_CHARS_PER_BLOCK) -> str:
    """
    Caps a retrieved block's content length before it goes into the
    prompt — but NOT uniformly. A table's content is actually two very
    different things glued together (see visual_processor.py): the
    precise markdown table itself (generated directly from the PDF by
    Docling — exact numbers, not an AI guess) plus an appended prose
    caption written by the vision model. Blindly truncating both
    equally risks cutting off the exact number a question needs — a
    real, valid concern raised when this was first built, not a
    hypothetical. So table data is NEVER truncated here; only the
    caption glued onto it is capped. Text/image blocks (pure prose,
    no structured data to protect) still get the simple cap.
    """
    if block_type == "table":
        if TABLE_CAPTION_MARKER in text:
            table_part, caption_part = text.split(TABLE_CAPTION_MARKER, 1)
            if len(caption_part) > max_chars:
                caption_part = caption_part[:max_chars].rstrip() + " …[truncated]"
            return f"{table_part}{TABLE_CAPTION_MARKER}{caption_part}"
        # No caption marker at all (e.g. captioning failed for this
        # block) — the entire content IS the table, so there's nothing
        # safe to trim. Return it fully intact rather than falling
        # through to the generic cap below, which would chop the table
        # data itself.
        return text

    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " …[truncated]"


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
    MAX_IMAGES = MAX_IMAGES_PER_ANSWER

    for r in retrieved:
        header = f"[Page {r['page_num']}, type={r['block_type']}, block_id={r['block_id']}]"
        content = _truncate_content(r["content"], r["block_type"])
        is_visual = r["block_type"] in ("image", "table") and r.get("image_path") and Path(r["image_path"]).exists()

        if is_visual and images_used < MAX_IMAGES:
            label = f"Caption: {content}" if r["block_type"] == "image" else content
            parts.append({"type": "text", "text": f"{header}\n{label}"})
            parts.append(_image_url_part(r["image_path"]))
            images_used += 1
        else:
            parts.append({"type": "text", "text": f"{header}\n{content}"})
    return parts


def _estimate_prompt_tokens(context_parts: list) -> int:
    """
    Rough estimate of how many tokens a set of context parts will cost —
    good enough to decide "will this fit," not precise token counting.
    Text: ~chars/4 (standard rule-of-thumb ratio). Images: a fixed,
    deliberately conservative per-image estimate (see config.py) — good
    enough to catch the real failure mode (too many/too large blocks)
    without needing to actually call a tokenizer.
    """
    total = 0
    for part in context_parts:
        if part.get("type") == "text":
            total += len(part["text"]) // ESTIMATED_CHARS_PER_TOKEN
        elif part.get("type") == "image_url":
            total += ESTIMATED_TOKENS_PER_IMAGE
    return total


def _fit_within_token_budget(retrieved: list) -> list:
    """
    Trims the retrieved list — already sorted best-first by the
    reranker — from the LOW-relevance end until the estimated total
    request size fits under Groq's TPM limit, with room reserved for
    the completion budget and prompt overhead.

    Why this exists: per-block caps (image count, chars per block) each
    bound their own piece, but nothing previously guaranteed the SUM
    stayed under budget — a real request hit the ceiling three times on
    the same document despite those caps, because how many blocks
    happen to be retrieved (and how many of them are images) varies
    per-question. This measures the actual assembled request and
    adaptively cuts from the bottom of the ranking — the least relevant
    result — rather than applying the same fixed trim to every request
    regardless of whether it's actually needed.

    Always keeps at least one block, even if that alone doesn't fit
    under the target — a real (if imperfect) answer beats an empty one.
    """
    target_max_tokens = GROQ_TPM_LIMIT - MAX_COMPLETION_TOKENS - PROMPT_OVERHEAD_TOKENS

    trimmed = list(retrieved)
    while len(trimmed) > 1:
        estimated = _estimate_prompt_tokens(build_context_parts(trimmed))
        if estimated <= target_max_tokens:
            break
        trimmed = trimmed[:-1]  # drop the lowest-ranked (last) block

    return trimmed


def answer_question(query: str, doc_id: str | None = None, top_k: int = 6, history: list | None = None) -> dict:
    """
    Full RAG answer: condense (if history given) -> retrieve -> build
    multimodal context -> generate.

    history: optional list of {"role": "user"|"assistant", "content": str}
    dicts from earlier turns in this conversation, chronological order,
    NOT including the current query. When provided, a follow-up question
    like "what about sales?" gets rewritten into a standalone question
    ("what was sales headcount?") before retrieval runs — otherwise
    retrieval has no way to know what "sales" is being compared against.

    Returns {"answer": str, "sources": list of block_ids,
             "sources_detail": full retrieved block data,
             "search_query": the actual query used for retrieval — same
             as `query` if no history was given or condensing wasn't needed}
    """
    search_query = _condense_query(query, history) if history else query

    retrieved = hybrid_search(search_query, doc_id=doc_id, top_k=top_k)
    if not retrieved:
        return {"answer": "No relevant content found for this query.", "sources": [], "search_query": search_query}

    retrieved = _fit_within_token_budget(retrieved)
    context_parts = build_context_parts(retrieved)
    context_parts.append({"type": "text", "text": f"\nQuestion: {search_query}"})

    client, model = get_llm_client()
    response = _call_with_retries(
        lambda: client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": context_parts},
            ],
            # See config.py for the full story: raised from the original
            # 1000 (which caused truncated <think> blocks to leak
            # through), then pulled back from an over-eager 2000 after
            # THAT combined with attached images to exceed Groq's 8000
            # TPM cap outright. This value + MAX_IMAGES_PER_ANSWER were
            # tuned together against that real limit — only actually
            # relevant when LLM_PROVIDER="groq"; Ollama has no TPM
            # ceiling of its own to worry about, but the same budget
            # still keeps answers reasonably concise either way.
            **max_tokens_kwarg(MAX_COMPLETION_TOKENS),
        )
    )

    raw_answer = response.choices[0].message.content.strip()
    clean_answer = clean_llm_text(
        raw_answer,
        fallback="I wasn't able to finish forming an answer that time — could you try asking again?",
    )

    return {
        "answer": clean_answer,
        "sources": [r["block_id"] for r in retrieved],
        "sources_detail": retrieved,  # full block info (type, page, image_path) — used by the UI for source chips
        "search_query": search_query,  # the actual query retrieval ran on — useful for debugging/transparency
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