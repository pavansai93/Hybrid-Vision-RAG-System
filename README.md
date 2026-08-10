# Hybrid Vision RAG

A self-hosted, hybrid retrieval-augmented generation pipeline that handles
text, tables, and charts/images from PDFs — without the cost of sending
every page as an image to a vision model, and without sending documents
to a third-party cloud parser.

**Evaluated result: 100% retrieval hit-rate and 100% answer correctness**
on a labeled test set spanning text, table, and chart queries (see
[Evaluation](#evaluation) below).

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
  block ID generation, think-tag stripping, retry/backoff behavior, image
  cap enforcement. No models loaded, no network calls, runs in CI on
  every push via `.github/workflows/tests.yml`.
  ```bash
  pytest tests/test_hybrid_retriever.py tests/test_parser.py tests/test_generator.py -v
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

- **Tested on one generated sample PDF.** Real-world documents — rotated
  pages, dense multi-column layouts, scanned/image-only pages — are
  untested. Docling should handle these better than the earlier PyMuPDF
  version, but this hasn't been verified against messy real documents yet.
- **No OCR fallback** for fully scanned/non-text PDFs.
- **No resumable ingestion** — a crash partway through `ingest.py`
  currently means re-running the whole file from scratch.
- **In-process BM25 index rebuild** — currently rebuilt per query rather
  than persisted, which won't scale past a handful of documents.
- **CLI only** — no UI yet.

## Roadmap

- [ ] Test against real, messy PDFs (not just the generated sample)
- [x] Unit tests + CI (GitHub Actions)
- [ ] Dockerfile for one-command setup
- [ ] Minimal demo UI (Streamlit/Gradio)
- [ ] Resumable/incremental ingestion
- [ ] Agentic layer on top of this retrieval pipeline (next project phase)