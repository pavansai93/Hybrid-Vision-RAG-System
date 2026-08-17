# Hybrid Vision RAG

A self-hosted, hybrid retrieval-augmented generation pipeline that handles
text, tables, and charts/images from PDFs — without the cost of sending
every page as an image to a vision model, and without sending documents
to a third-party cloud parser.

**Evaluated result: 100% retrieval hit-rate and 100% answer correctness**
on a labeled test set spanning text, table, and chart queries (see
[Evaluation](#evaluation) below).

Every model name used across the pipeline lives in one place: `config.py`.
If a model ever gets deprecated (has happened — see the "why these tools"
section below), it's a one-line fix there, not a hunt across files.

## Architecture

```
PDF
 │
 ▼
┌─────────────────────┐
│  Docling (parser)    │  Layout-aware, self-hosted. Classifies every
│  ingestion/parser.py │  region as text / table / image. Crops tables
└──────────┬───────────┘  and images individually — never full pages.
           │
           ▼
┌─────────────────────────┐
│  Groq Vision (captioner) │  Cropped tables/images → detailed text
│  visual_processor.py     │  description. Cached, retried on transient
└──────────┬───────────────┘  network errors.
           │
           ▼
┌─────────────────────────┐
│  BGE-large embeddings    │  Text and captioned visual blocks embedded
│  hybrid_retriever.py     │  uniformly — retrieval doesn't need to know
└──────────┬───────────────┘  the difference between a chart and a paragraph.
           │
           ▼
┌─────────────────────┐
│  Chroma (storage)    │  Embedded vector store. No server, no setup —
│  vector_store.py     │  persists to a local folder.
└──────────┬───────────┘
           │
           ▼
   ┌───────────────────────────────────────────┐
   │  Hybrid retrieval (query time)             │
   │  BM25 (lexical) + cosine (semantic)        │
   │  → Reciprocal Rank Fusion                  │
   │  → BGE reranker v2 (final precision pass)  │
   └───────────────────┬─────────────────────────┘
                        │
                        ▼
           ┌─────────────────────────────┐
           │  Generation (Groq)           │
           │  generator.py                │
           │  Retrieved TABLE/IMAGE       │
           │  blocks get their actual     │
           │  cropped image attached to   │
           │  the prompt — not just the   │
           │  caption text.               │
           └─────────────────────────────┘
                        │
                        ▼
                Grounded, cited answer
```

## Why these tools (and what I didn't pick)

Every choice here was made against a specific alternative, not by default.

**Docling over PyMuPDF or LlamaParse.**
PyMuPDF is fast but rule-based — weak on complex tables and multi-column
layouts. LlamaParse uses vision-LLMs and is marginally more accurate on
messy documents, but it's a **cloud API**: every PDF gets uploaded to a
third party, with no on-premises option at all. Docling runs entirely
locally (model weights download once, then everything is offline), which
matters for any pipeline handling sensitive or client documents — the
kind of constraint that shows up in real regulated/air-gapped environments,
not just this portfolio project.

**Chroma over pgvector/Postgres.**
Postgres+pgvector is the more "production" pattern for a large-scale
system, but it means standing up and managing a database server. Chroma
runs embedded, persists to disk automatically, and needs zero setup —
the right tradeoff for a project this size. Worth swapping to
pgvector/Postgres (or a managed vector DB) if this ever needs to scale
past a single machine or serve concurrent writers.

**Groq (free tier) over Anthropic/Gemini APIs.**
Started with Claude's API, hit a billing wall; tried Gemini, hit a
project-quota wall (0 free-tier requests allotted). Groq's free tier
needs no credit card and includes a vision-capable model
(`qwen/qwen3.6-27b`), which is why captioning and generation run on it.
This is a cost decision, not a quality one — any OpenAI-compatible
vision-capable endpoint is a drop-in replacement (see
`ingestion/visual_processor.py` and `generation/generator.py`).

**Crop resolution reduced for storage, after captioning.**
Storing every table/chart crop at full resolution adds up fast on
lengthy, image-heavy documents — a real constraint raised when
discussing deploying something like this in a storage-limited
environment. The vision model reads the full-resolution crop first (so
caption quality is unaffected), then the stored copy gets shrunk
afterward (`config.CROP_STORAGE_SCALE`, default 0.5). Measured, not
estimated: cut storage by 42-60% on real crops in this project, with no
visible quality loss for typical charts/tables. Notably, switching to
JPEG format made no meaningful difference for this content — PNG
already compresses flat colors and sharp text well; the real lever is
resolution, not format. See `ingestion/parser.py`'s
`downscale_crop_for_storage()`.

**Repeated images deduplicated at the source.** Long documents often
repeat the exact same image many times — a logo in every page header,
a template diagram reused across sections. Each occurrence used to get
its own crop file and its own captioning call. Now, every crop's
content hash is checked against every other crop's — genuine
byte-for-byte duplicates collapse to one physical file, with all other
occurrences repointed to it. Deliberately conservative (exact matches
only, never "visually similar") — a false merge would be worse than
missing a dedup opportunity. This also means the existing caption
cache (already keyed by file path) picks up the benefit automatically:
once duplicate blocks share a path, a cache hit skips the LLM call for
every occurrence after the first, with zero changes needed to the
captioning logic itself. See `ingestion/parser.py`'s
`_deduplicate_crops()`.

**Native document captions used directly, skipping the LLM call
entirely when possible.** Many documents — academic papers especially —
already have a real, author-written caption sitting right next to a
figure or table ("Figure 3: The average token length of our claims.").
Calling an AI model to re-describe something the document already
describes for free is pure waste — both in latency and against a real
constraint (Groq's shared free-tier rate limits, hit repeatedly during
testing). The parser checks the text block immediately before AND
after every table/image for this pattern (figures conventionally
caption below; tables conventionally caption above) — a plain string
match on already-parsed text, not a new loop or measurable added cost.
When found, that real caption is used as-is; the LLM is only called for
the images/tables that don't have one. See `ingestion/parser.py`'s
`_apply_native_captions()`.

**CLIP as a third retrieval channel — evaluated, built, tested, and
deliberately removed.**
Captioning is inherently lossy: a vision LLM compresses an image into a
paragraph, and anything it doesn't think to mention becomes invisible
to retrieval. Built a working fix for this — a CLIP channel that
embeds table/image crops directly, bypassing captions entirely — and
confirmed it worked: it correctly surfaced a chart whose caption had
failed outright (empty string, from a real Groq rate-limit event
during testing), something no amount of BM25/BGE tuning could recover,
since there was no text left to search at all.

**Removed anyway, on purpose.** The target deployment for this
architecture is a single-CPU, resource-constrained environment (an
internal client system, not a cloud server) — and a second embedding
model plus a second vector collection is real, permanent overhead for
a benefit that only matters when captioning fails outright, which is
the rare case, not the common one. Kept instead: the resolution-reduced
crop is still attached directly to the LLM as a real image at
generation time (see `generator.py`) — so a correctly-captioned chart
loses nothing, and the retrieval pipeline itself stays simpler and
lighter for the actual deployment target. This is a live, honest
tradeoff, not a settled one — worth revisiting if caption-failure rate
in production turns out to matter more than expected. (For the curious:
CLIP is also measurably weak at reading exact numbers and fine print —
it understands "a bar chart", not "Q3 was 135" — so even with it in
place, captions stayed the backbone for precision; the channel would
never have replaced BM25/BGE, only supplemented them.)

**BGE-large + BGE reranker v2 over MiniLM baselines.**
Hybrid BM25+cosine+cross-encoder reranking is the current (2026)
production-standard retrieval pattern — not a corner cut, an industry
convergence point. But the specific models matter: `all-MiniLM-L6-v2`
and `ms-marco-MiniLM-L-6-v2` are small, fast, and measurably weaker than
`BAAI/bge-large-en-v1.5` and `BAAI/bge-reranker-v2-m3`, which are still
free and local but meaningfully stronger. Verified: swapping models
changed real retrieval output on the same test query (an image block
appeared in top results with BGE that didn't rank with the smaller models).

**What I deliberately did NOT add:**
- **Contextual retrieval** (prepending LLM-generated context to each
  chunk before embedding) — built and benchmarked, genuinely improves
  retrieval on text+table documents per published research, but adds an
  LLM call per chunk at ingestion time. Left out of the current pipeline
  to keep ingestion cost/latency down; the module still exists
  (`ingestion/contextualizer.py`) and can be re-enabled.
- **HyDE / query expansion** — evidence-based skip, not an oversight.
  Published benchmarks show limited-to-negative benefit on precise
  numerical queries (exactly this project's use case — headcount
  numbers, revenue figures), and it adds a query-time LLM call.
- **RAPTOR** (hierarchical retrieval) — real gains on very long documents
  (legal contracts, annual reports), unnecessary complexity at the
  document scale this project targets.

## Quickstart

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here   # free, no credit card: https://console.groq.com/keys

# no PDF handy? generate a mixed-content sample (text + table + chart):
python tests/make_sample_pdf.py

# full pipeline: parse -> caption -> embed -> store
python ingest.py tests/sample.pdf

# ask a question
python -m generation.generator "how did engineering headcount change?" sample

# run the eval suite
python -m tests.eval
```

No database server to install — Chroma persists to a local `chroma_db/`
folder automatically. First run downloads model weights (Docling's
layout models, BGE embeddings, BGE reranker) — a few GB total, one-time.

## Testing

Two separate layers, deliberately kept apart:

- **Unit tests** (`tests/test_*.py`) — pure logic only: RRF fusion math,
  block ID generation, think-tag stripping, retry/backoff behavior,
  image cap enforcement, content-length truncation (table data protected,
  captions capped), BM25 cache build/load/invalidate. No models loaded,
  no network calls, runs in CI on every push via
  `.github/workflows/tests.yml`.
  ```bash
  pytest tests/test_hybrid_retriever.py tests/test_parser.py tests/test_generator.py tests/test_bm25_store.py -v
  ```
- **Eval suite** (`tests/eval.py`) — the real pipeline against real
  models and a real (free-tier) API call, checked against known ground
  truth. Deliberately *not* run in CI (would need a `GROQ_API_KEY` secret
  and a pre-populated vector store) — run manually, see
  [Evaluation](#evaluation) above.

## Evaluation

`tests/eval.py` runs a labeled 6-question test set against known ground
truth (exact values from the generated sample PDF), checking two things
independently per question:

1. **Retrieval hit-rate** — did the correct block *type* (text/table/image)
   show up in the top-6 retrieved results at all?
2. **Answer correctness** — does the generated answer contain the actual
   expected facts?

Separating these two matters: a retrieval miss and a generation error are
different bugs with different fixes, and conflating them hides which one
you actually have.

**Current result: 6/6 retrieval hits, 6/6 correct answers (100%/100%)**
across questions specifically targeting text, table, and chart content.

## Known limitations (honest, not hidden)

- **Parsing verified against a real messy document, generation/retrieval
  not yet re-run at that scale.** Ran the Docling parser against the
  IRS 1040 instructions booklet (100+ pages, dense multi-column layout,
  real tables, embedded form graphics) — correctly parsed into 3,602
  blocks (3,380 text, 42 tables, 180 images), confirming the parser
  itself handles real-world complexity, not just the clean generated
  sample. Full ingestion (captioning all 222 table/image blocks via
  Groq + embedding + a real question) hasn't been run on this document
  yet — that's the next step to validate end-to-end at this scale.
- **No OCR fallback** for fully scanned/non-text PDFs.
- **No resumable ingestion** — a crash partway through `ingest.py`
  currently means re-running the whole file from scratch.
- **BM25 index persistence has no size cap or expiry** — `bm25_cache/`
  grows by one file per ingested document and never prunes itself.
  Fine at personal-library scale; would need a cleanup policy at scale.

## Roadmap

- [x] Test parser against a real, messy PDF (IRS 1040 instructions —
      3,602 blocks correctly classified)
- [ ] Run full pipeline (caption + embed + query) on that same real
      document, not just the parser stage
- [x] Unit tests + CI (GitHub Actions)
- [ ] Dockerfile for one-command setup
- [x] Demo UI (Streamlit) — document library, chat, evidence strip
- [x] Persisted BM25 index (build once, cache to disk, invalidate on change)
- [ ] Resumable/incremental ingestion
- [ ] Deploy to Streamlit Community Cloud (shareable link)
- [ ] Agentic layer on top of this retrieval pipeline (next project phase)