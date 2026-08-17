"""
Central model configuration — the single place every model name lives.

Why this file exists: Groq deprecated a model mid-project one night, and
fixing it meant hunting down and editing the same MODEL_NAME constant in
two separate files (ingestion/visual_processor.py and
generation/generator.py) because it had been duplicated instead of
shared. This file exists so that never happens again — change a model
name once, here, and every module that uses it picks it up automatically.
"""

# Which LLM provider to use for captioning + generation — "groq" (free
# tier, real rate limits — the source of a lot of tonight's pain) or
# "ollama" (fully local, zero rate limits, but needs Ollama running on
# this machine with a vision-capable model pulled). Change this ONE
# value to switch providers everywhere — see llm_provider.py, which is
# the single shared place that reads it (avoids the exact duplication
# mistake that already happened once tonight with retry logic living
# separately in two files).
LLM_PROVIDER = "ollama"  # or "ollama"

# Groq vision-capable model — used for BOTH table/image captioning
# (ingestion/visual_processor.py) and final answer generation
# (generation/generator.py). Groq occasionally deprecates/renames models
# as they roll new versions in; if this 404s, check
# https://console.groq.com/docs/vision for the current vision-capable
# model and update it here ONLY.
GROQ_MODEL = "qwen/qwen3.6-27b"

# Local Ollama vision model — confirmed working via a real standalone
# test (correctly read values within 1-2 tokens of the true numbers off
# a real chart, correctly identified axis labels and trend). Requires
# `ollama pull qwen2.5vl:7b` and Ollama running locally first — see
# https://ollama.com. Zero rate limits, since nothing is shared with
# other users — the whole reason this exists, after hitting Groq's TPM/
# daily limits repeatedly in one night.
OLLAMA_MODEL = "qwen2.5vl-8k"  # custom Modelfile with num_ctx raised to 8192 —
                                # Ollama's OpenAI-compatible endpoint has no way
                                # to set context size per-request (confirmed in
                                # Ollama's own docs); a real request hit the
                                # 4096-token default and failed outright. This
                                # points at a custom-built model instead of the
                                # base "qwen2.5vl:7b" (see Modelfile at project
                                # root — "ollama create qwen2.5vl-8k -f Modelfile").

# Ollama's OpenAI-compatible local endpoint — standard, well-documented
# default. The OpenAI SDK requires a non-empty api_key string even
# though Ollama doesn't actually check it; "ollama" is the conventional
# placeholder value people use for this.
OLLAMA_BASE_URL = "http://localhost:11434/v1"

# Local embedding model (retrieval/hybrid_retriever.py) — BAAI/bge-large
# was chosen over the smaller all-MiniLM-L6-v2 baseline for measurably
# stronger retrieval quality; still free and runs entirely locally.
EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"

# BGE embedding models are trained to expect this instruction prefix on
# the QUERY side only (never on passages/documents) — omitting it
# measurably hurts retrieval quality. See the BAAI/bge-large-en-v1.5
# model card. Kept alongside EMBED_MODEL_NAME since the two are coupled:
# if you ever swap embedding models, revisit whether this prefix still
# applies (not every embedding model wants one).
EMBED_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Local reranker model (retrieval/hybrid_retriever.py) — BAAI/bge-reranker-v2-m3
# was chosen over the smaller ms-marco-MiniLM-L-6-v2 baseline for the same
# reason as the embedding model above.
RERANK_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# Reduces table/image crop resolution AFTER captioning, before long-term
# storage — cuts disk usage roughly 40-55% for chart/table-style content
# (measured directly, not estimated) with no meaningful visible quality
# loss for typical business documents. 1.0 = no reduction (full
# resolution kept). Lower this further (e.g. 0.35) for genuinely
# storage-constrained deployments. See
# ingestion/parser.py's downscale_crop_for_storage().
CROP_STORAGE_SCALE = 0.5

# Note: this project evaluated and built a third retrieval channel using
# CLIP (embedding table/image crops directly, bypassing captions) — see
# retrieval/hybrid_retriever.py's module docstring for the reasoning
# behind building it, testing it, and then removing it for a
# single-CPU, resource-constrained deployment target.

# Groq's free tier caps requests at 8,000 tokens per minute (TPM) — and
# that cap includes max_completion_tokens (the reserved budget for the
# answer), not just the prompt itself. Hit this directly in real use:
# raising max_completion_tokens to 2000 (to fix a truncated-<think>
# problem, see generation/generator.py's _clean_answer) combined with 5
# attached images pushed a real request to 8,273 tokens — 273 over the
# limit, request rejected outright (413, not even attempted). Images are
# the bigger cost driver (each one is genuinely expensive in tokens), so
# this fix pulls on that lever first rather than just shrinking the
# completion budget back down and reintroducing the original truncation
# problem.
MAX_IMAGES_PER_ANSWER = 3        # was 5 — fewer attached images leaves more budget headroom
MAX_COMPLETION_TOKENS = 1500     # was 2000 — still notably more than the original 1000 that
                                  # caused truncation, but leaves real margin under the 8000 TPM cap

# Discovered on a real, denser document (an academic paper — long
# paragraphs, wide multi-column tables): the image cap alone wasn't
# enough. A request that fit fine on a small synthetic sample PDF blew
# past the 8000 TPM limit on this real one (9152 requested), even with
# the SAME image cap — because retrieved TEXT content (long paragraphs,
# wide table markdown) has no size limit at all. This caps each
# retrieved block's content individually, so worst-case prompt size
# stays bounded regardless of how dense the source document is — not
# just re-tuned for one specific document that happened to trigger this.
MAX_CONTENT_CHARS_PER_BLOCK = 600

# Hit this TPM ceiling a THIRD time even with the two fixes above in
# place — on the same document, after fixing an unrelated bug (query
# condensing was corrupting search results; fixing it meant retrieval
# started genuinely finding more relevant content than before, which
# also meant more of it). Individual per-block caps (images, chars)
# don't guarantee the SUM stays under budget — they just cap the
# pieces, not the whole. This is the real fix: actually estimate total
# request size before sending, and trim the least-relevant retrieved
# blocks (already rank-sorted) until it provably fits, instead of
# hoping tuned constants add up correctly for every document.
GROQ_TPM_LIMIT = 8000

# Rough, deliberately conservative token-per-character estimate. The
# common rule of thumb is ~4 chars/token for everyday English prose —
# used 4 initially, but synthetic testing against this real failure
# couldn't reproduce anywhere near the actual overflow (a real request
# hit 10,086 tokens; test data built to look similarly-sized only
# estimated ~3,000-4,000), meaning 4 was too generous for this content
# specifically (dense academic text — technical terms, numbers,
# citations — tokenizes less efficiently than common prose). Lowered to
# 3: fewer characters "bought" per estimated token, so the safety
# margin is real rather than theoretical.
ESTIMATED_CHARS_PER_TOKEN = 3

# Same reasoning — raised from 1000 to a genuinely conservative
# estimate rather than a guess that couldn't reproduce the real
# failure in testing.
ESTIMATED_TOKENS_PER_IMAGE = 1500

# Buffer for the system prompt, the "Question: ..." suffix, and general
# safety margin — reserved off the top before computing how much room
# is left for retrieved context. Raised from 300 for the same reason
# as the two estimates above: the original margin wasn't wide enough
# to have caught the real failure this is meant to prevent.
PROMPT_OVERHEAD_TOKENS = 500