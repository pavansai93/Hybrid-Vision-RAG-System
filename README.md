# Hybrid Vision RAG System

A local-first, hybrid Retrieval-Augmented Generation (RAG) system for PDFs containing **text, tables, and charts/images** — without the cost of sending every page as an image to a vision model and without uploading source documents to a third-party cloud parser.

Document parsing, embeddings, reranking, and vector/lexical storage all run locally. A vision-capable LLM (Groq free tier by default, or local Ollama) is called only for **captioning pure images that lack native document captions** and **generating the final answer** (with the actual cropped table/chart images attached directly to the prompt).

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Ingestion Pipeline](#ingestion-pipeline)
- [Storage Layer](#storage-layer)
- [Retrieval & Generation Pipeline](#retrieval--generation-pipeline)
- [Core Data Model](#core-data-model)
- [Configuration & Provider Switching](#configuration--provider-switching)
- [Key Architectural Decisions & Tradeoffs](#key-architectural-decisions--tradeoffs)
- [Project Structure](#project-structure)
- [Quickstart (How to Run)](#quickstart-how-to-run)
- [Testing & Evaluation](#testing--evaluation)
- [Known Limitations & Roadmap](#known-limitations--roadmap)

---

## System Architecture

```mermaid
flowchart TB
    subgraph UI["User Interfaces"]
        ST["Streamlit Web App (ui/app.py)<br/>Upload · Library · Chat · Evidence Strip"]
        CLI["CLI Entrypoints<br/>ingest.py · hybrid_retriever.py · generator.py · inspect_db.py"]
    end

    subgraph Ingest["Ingestion Pipeline"]
        PDF["Input PDF"]
        P["Docling Parser (ingestion/parser.py)<br/>docling-slim · do_ocr=False<br/>Classifies Text / Table / Image"]
        OPT["Pre-Caption Optimizations<br/>SHA-256 crop deduplication<br/>Native caption matching (Fig./Table N)"]
        VP["Vision Captioner (ingestion/visual_processor.py)<br/>Captions pure images only (skips tables & native captions)<br/>Retries + &lt;think&gt; cleanup + incremental JSON cache"]
        COMP["Crop Downscaling<br/>PNG resize (CROP_STORAGE_SCALE = 0.5)<br/>Runs AFTER captioning"]
        EMB_I["BGE-large Passage Encoder<br/>BAAI/bge-large-en-v1.5"]
    end

    subgraph Storage["Local Persistent Storage"]
        CHROMA[("Chroma DB (chroma_db/)<br/>Collection: vision_rag_blocks<br/>HNSW cosine space")]
        BM25[("BM25 Cache (bm25_cache/)<br/>&lt;doc_id&gt;.pkl + _all.pkl")]
        CROPS[("Cropped Visuals (crops/&lt;doc_id&gt;/)<br/>Downscaled PNG crops")]
        CCACHE[("Caption Cache<br/>storage/_caption_cache.json")]
    end

    subgraph Query["Query & Generation Pipeline"]
        Q["User Question + Chat History"]
        COND["Query Condenser (_condense_query)<br/>Rewrites follow-ups into standalone queries"]
        EMB_Q["BGE-large Query Encoder<br/>Instruction prefix applied"]
        R_BM25["BM25 Lexical Search<br/>Top 20 candidates"]
        R_VEC["Chroma Vector Search<br/>Top 20 candidates"]
        RRF["Reciprocal Rank Fusion (RRF)<br/>k = 60"]
        RERANK["Cross-Encoder Reranker<br/>BAAI/bge-reranker-v2-m3"]
        BUDGET["Token-Budget Guard<br/>Table-safe truncation + adaptive trimming<br/>Fits GROQ_TPM_LIMIT (8,000)"]
        GEN["Multimodal Generation (generation/generator.py)<br/>Attaches up to 3 real PNG crops"]
        CLEAN["Output Cleaner (text_cleanup.py)<br/>Strips complete &amp; truncated &lt;think&gt; tags"]
    end

    subgraph LLM["LLM Provider Layer (llm_provider.py)"]
        PROV["Config Switch: config.LLM_PROVIDER<br/>Groq: qwen/qwen3.6-27b<br/>Ollama: qwen2.5vl-8k (local)"]
    end

    ST --> PDF
    CLI --> PDF
    PDF --> P --> OPT --> VP --> COMP --> EMB_I --> CHROMA
    OPT --> CROPS
    COMP --> CROPS
    VP <--> CCACHE
    VP <--> PROV
    CHROMA --> BM25

    ST --> Q
    CLI --> Q
    Q --> COND
    COND <--> PROV
    COND --> EMB_Q --> R_VEC
    COND --> R_BM25
    CHROMA --> R_VEC
    BM25 --> R_BM25
    R_BM25 --> RRF
    R_VEC --> RRF
    RRF --> RERANK --> BUDGET --> GEN
    CROPS -. "base64 PNG crops" .-> GEN
    GEN <--> PROV
    GEN --> CLEAN --> ST
    CLEAN --> CLI
```

### Technology Stack

| Layer | Choice | Runs | Purpose |
| --- | --- | --- | --- |
| **PDF Parsing** | `docling-slim` (`do_ocr=False`) | Local | Layout-aware extraction of text, markdown tables, and cropped table/picture PNGs |
| **Embeddings** | `BAAI/bge-large-en-v1.5` (`sentence-transformers`) | Local | 1024-d normalized vectors for text, tables, and image captions |
| **Lexical Search** | `rank-bm25` (`BM25Okapi`) | Local | Exact keyword/number matching persisted to disk via pickle |
| **Reranking** | `BAAI/bge-reranker-v2-m3` (`CrossEncoder`) | Local | Final high-precision relevance scoring over fused candidates |
| **Vector Store** | `chromadb` (`PersistentClient`) | Local | Zero-server embedded HNSW cosine vector store |
| **Vision LLM** | Groq (`qwen/qwen3.6-27b`) or Ollama (`qwen2.5vl-8k`) | API / Local | Pure-image captioning, query condensing, and multimodal answer generation |
| **UI** | `streamlit` | Local | Upload, library management, live ingestion stages, chat, and evidence cards |

---

## Ingestion Pipeline

Entry point: `ingest.py` (`ingest(pdf_path, on_stage=None)`).

Each PDF goes through **five sequential stages** (reported live to the Streamlit UI via `on_stage`):

1. **Layout-Aware Parsing (`ingestion/parser.py`)**
   - Uses `docling-slim` (`DocumentConverter` with `PdfPipelineOptions`: `generate_page_images=True`, `generate_picture_images=True`, `images_scale=2.0`, `do_table_structure=True`, `do_ocr=False`).
   - Iterates document elements in reading order and converts them into uniform `PageBlock` objects:
     - `TableItem` → markdown table in `.text` + cropped PNG saved to `crops/<doc_id>/p<page>_table_<i>.png`.
     - `PictureItem` → cropped PNG saved to `crops/<doc_id>/p<page>_img_<i>.png` (`.text` empty until captioned).
     - `TextItem` → stripped plain text in `.text`.
   - **Crop deduplication (`_deduplicate_crops`)**: Computes a SHA-256 hash of every crop file; byte-identical duplicates (e.g. repeated header logos) are unlinked and repointed to a single canonical path. Blocks keep their individual `block_id` and page provenance while sharing storage and caption-cache hits.
   - **Native caption matching (`_apply_native_captions`)**: Inspects the immediately following and immediately preceding `text` block (checking after first for figures, then before for tables) against `^(figure|fig\.?|table)\s+\d+`. When matched, the author-written caption is used directly and `needs_caption` is set to `False`, skipping the LLM call completely.

2. **Selective Vision Captioning (`ingestion/visual_processor.py`)**
   - **Skips `table` blocks** (Docling's markdown extraction already captures exact values and structure).
   - **Skips `image` blocks with `needs_caption=False`** (native document caption already attached).
   - Checks `storage/_caption_cache.json` (keyed by `image_path`). Cache hits reuse the stored description with no API call.
   - On cache miss, sends the full-resolution crop PNG to the configured vision LLM with retry + exponential backoff (2s, 4s, 8s on HTTP `429`, `500`, `502`, `503`, `504`, `httpx.TimeoutException`, and `httpx.ConnectError`).
   - Passes the raw output through `clean_llm_text()` (`text_cleanup.py`) so reasoning traces never pollute searchable text.
   - Calls `on_new_caption` immediately after each new caption so `ingest.py` persists the cache incrementally — if a long run fails partway through, already-captioned images are not lost.

3. **Post-Caption Crop Compression (`downscale_crop_for_storage`)**
   - Resizes stored PNG crops **after** captioning so vision caption quality stays full-resolution while long-term disk usage drops (configured by `config.CROP_STORAGE_SCALE`, default `0.5`).
   - Keeps PNG format with `optimize=True` (charts and sharp text compress well losslessly; switching to JPEG gave negligible gains).

4. **Uniform Embedding (`retrieval/hybrid_retriever.py`)**
   - Embeds every block's `text_for_embedding()` with `BAAI/bge-large-en-v1.5` (`normalize_embeddings=True`), with **no** query prefix on the passage side.

5. **Persistence & Indexing (`storage/vector_store.py`, `storage/bm25_store.py`)**
   - Upserts all blocks into Chroma (`vision_rag_blocks`).
   - Builds and caches the per-document BM25 index (`bm25_cache/<doc_id>.pkl`).
   - Invalidates the combined corpus cache (`bm25_cache/_all.pkl`) since the global corpus changed.

---

## Storage Layer

All state is stored locally on disk (and git-ignored so generated data never pollutes the repo):

| Path | Managed By | Contents |
| --- | --- | --- |
| `chroma_db/` | `storage/vector_store.py` | Persistent Chroma database, single collection `vision_rag_blocks` (`hnsw:space: cosine`). Metadata per block: `doc_id`, `page_num`, `block_type`, `image_path`. |
| `bm25_cache/<doc_id>.pkl` | `storage/bm25_store.py` | Pickled `(BM25Okapi, rows)` scoped to one document. Each row stores the full block dict (`block_id`, `doc_id`, `page_num`, `block_type`, `content`, `image_path`) so pure-BM25 winners never trigger `KeyError` at generation time. |
| `bm25_cache/_all.pkl` | `storage/bm25_store.py` | Pickled combined BM25 index for cross-document queries (`doc_id=None`). Invalidated on every ingest or delete. |
| `crops/<doc_id>/*.png` | `ingestion/parser.py` | Cropped table and picture PNGs (downscaled after captioning). |
| `storage/_caption_cache.json` | `ingest.py` | Map of `image_path -> caption` updated incrementally during ingestion. |
| `uploaded_pdfs/` | `ui/app.py` | Uploaded PDFs + `_metadata.json` tracking `uploaded_at`, `size_bytes`, `doc_id`, `status` (`uploaded` / `scanning` / `ingested`), `content_hash`, and `total_blocks`. |

Deleting a document from the Streamlit UI (`delete_document()`) cascades across all five locations: Chroma blocks, per-doc BM25 cache, `_all` BM25 cache, uploaded PDF, `crops/<doc_id>/`, and `_metadata.json`.

---

## Retrieval & Generation Pipeline

Entry points: `retrieval/hybrid_retriever.py` (`hybrid_search`) and `generation/generator.py` (`answer_question`).

```mermaid
sequenceDiagram
    participant U as User
    participant G as generator.py
    participant L as LLM Provider
    participant R as hybrid_retriever.py
    participant B as bm25_store.py
    participant V as vector_store.py

    U->>G: answer_question(query, doc_id, top_k=6, history)
    opt history is non-empty
        G->>L: _condense_query(last 3 turns + query)
        L-->>G: standalone search_query (cleaned via clean_llm_text)
    end
    G->>R: hybrid_search(search_query, doc_id, top_k=6)
    R->>B: get_or_build(doc_id) -> top 20 BM25 IDs
    R->>V: vector_search(BGE query emb, doc_id, top_k=20)
    R->>R: _reciprocal_rank_fusion([bm25, vector], k=60) -> top 20
    R->>R: CrossEncoder(bge-reranker-v2-m3) rerank -> top_k
    R-->>G: ranked blocks with scores + metadata
    G->>G: _fit_within_token_budget() (adaptive tail trimming)
    G->>G: build_context_parts() (table-safe truncation + <= 3 base64 PNGs)
    G->>L: system prompt + multimodal user message
    L-->>G: raw answer (with retries/backoff)
    G->>G: clean_llm_text() (strip complete & unclosed <think> tags)
    G-->>U: {answer, sources, sources_detail, search_query}
```

### Key Safeguards in Generation

1. **Follow-Up Query Condensing (`_condense_query`)**: Uses the last 3 turns (`max_turns=3`, up to 6 messages) to rewrite vague follow-ups (e.g. *"what about sales?"*) into standalone retrieval queries. Uses `clean_llm_text(..., fallback=query)` so a truncated `<think>` block or API failure falls back safely to the original question.
2. **Table-Safe Content Truncation (`_truncate_content`)**: Prose and image captions are capped at `MAX_CONTENT_CHARS_PER_BLOCK` (`600` chars). For `table` blocks, markdown table data is **never truncated** — only an appended `\n\nDescription: ...` caption (if present) is capped.
3. **Adaptive Request Token Budget (`_fit_within_token_budget`)**: Computes a conservative token estimate (`chars // 3` for text, `1500` tokens per attached image) against `GROQ_TPM_LIMIT - MAX_COMPLETION_TOKENS - PROMPT_OVERHEAD_TOKENS` (`8000 - 1500 - 500 = 6000` tokens) and trims the lowest-ranked blocks until the request fits (always retaining at least 1 block).
4. **Multimodal Evidence Attachment (`build_context_parts`)**: For retrieved `table` and `image` blocks whose PNG crop exists on disk, attaches the actual base64-encoded image (up to `MAX_IMAGES_PER_ANSWER = 3`) so the LLM reads charts and tables directly rather than relying solely on captions.
5. **Reasoning-Tag Cleanup (`text_cleanup.py`)**: Strips both complete `<think>...</think>` pairs and dangling unclosed `<think>` suffixes from Qwen reasoning models across captions, condensed queries, and final answers.

---

## Core Data Model

Defined in `ingestion/parser.py`:

```python
@dataclass
class PageBlock:
    doc_id: str                 # PDF filename stem
    page_num: int               # 1-indexed page number from Docling provenance
    block_type: Literal["text", "table", "image"]
    bbox: tuple                 # (x0, y0, x1, y1)
    text: str = ""              # Display/markdown/caption content
    image_path: str = ""        # Path to cropped PNG (table & image blocks)
    embedding_text: str = ""    # Optional override; defaults to .text
    needs_caption: bool = True  # False if a native document caption was matched
    block_id: str = ""          # Auto: "{doc_id}_p{page}_{type}_{int(x0)}_{int(y0)}"
```

---

## Configuration & Provider Switching

Every model name and budget constant lives in a single file: **`config.py`**.

| Constant | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `"groq"` | `"groq"` or `"ollama"` — read exclusively by `llm_provider.py` |
| `GROQ_MODEL` | `"qwen/qwen3.6-27b"` | Vision-capable Groq model for captioning, condensing, and generation |
| `OLLAMA_MODEL` | `"qwen2.5vl-8k"` | Custom local model built from `Modelfile` (`qwen2.5vl:7b` with `num_ctx 8192`) |
| `OLLAMA_BASE_URL` | `"http://localhost:11434/v1"` | Ollama's OpenAI-compatible local endpoint |
| `EMBED_MODEL_NAME` | `"BAAI/bge-large-en-v1.5"` | Local dense embedding model |
| `EMBED_QUERY_INSTRUCTION` | `"Represent this sentence for searching relevant passages: "` | Applied on **query** embeddings only |
| `RERANK_MODEL_NAME` | `"BAAI/bge-reranker-v2-m3"` | Local cross-encoder reranker |
| `CROP_STORAGE_SCALE` | `0.5` | Resize factor applied to saved PNG crops after captioning (`1.0` disables) |
| `MAX_IMAGES_PER_ANSWER` | `3` | Maximum cropped images attached to a single generation call |
| `MAX_COMPLETION_TOKENS` | `1500` | Completion token budget (`max_completion_tokens` on Groq, `max_tokens` on Ollama) |
| `MAX_CONTENT_CHARS_PER_BLOCK` | `600` | Per-block character cap (protects markdown table data) |
| `GROQ_TPM_LIMIT` | `8000` | Target ceiling used by `_fit_within_token_budget()` |
| `ESTIMATED_CHARS_PER_TOKEN` | `3` | Conservative estimate for dense technical/numeric prose |
| `ESTIMATED_TOKENS_PER_IMAGE` | `1500` | Conservative per-image token estimate |
| `PROMPT_OVERHEAD_TOKENS` | `500` | Margin reserved for system prompt and question suffix |

`llm_provider.py` handles provider differences automatically — including sending `max_completion_tokens` for Groq (which deprecated `max_tokens`) and `max_tokens` for Ollama's OpenAI-compatible endpoint.

---

## Key Architectural Decisions & Tradeoffs

- **`docling-slim` + `do_ocr=False` over full `docling`:** The full `docling` meta-package pulls in `rapidocr` and standard `opencv-python` (requiring `libGL`/`libgthread`), which caused import-time crashes on headless cloud containers even alongside `opencv-python-headless`. `docling-slim` provides every parsing API this project uses with no RapidOCR/OpenCV dependency.
- **Chroma over Postgres/pgvector:** Runs embedded with zero server setup and persists straight to `chroma_db/`. Swap to a server-backed vector DB if concurrent writers or multi-node scale are ever needed.
- **Groq free tier / Ollama over paid vision APIs:** Any OpenAI-compatible vision endpoint drops straight into `llm_provider.py`.
- **Crop downscaling *after* captioning:** Measured 42–60% disk reduction on real crops while preserving full resolution for the vision model during captioning.
- **Skipping table captioning + native captions + SHA-256 dedup:** Minimizes LLM calls and free-tier rate-limit pressure without losing precision on structured tables or labeled figures.
- **CLIP image-embedding channel evaluated and removed:** A CLIP retrieval channel was built and confirmed able to rescue images whose caption failed outright, but was removed to keep the target single-CPU deployment lighter (avoiding a second embedding model and vector collection). Cropped images are still attached directly to the LLM at generation time.
- **BGE-large + BGE-reranker-v2-m3 over MiniLM baselines:** Measurably stronger local retrieval/reranking quality (e.g., surfacing chart blocks that smaller baselines missed).
- **Deliberately omitted:** HyDE / query expansion (limited-to-negative value on exact numerical queries, adds latency), RAPTOR (complexity not justified at target doc scale), and contextual retrieval (extra LLM call per chunk during ingestion).

---

## Project Structure

```text
.
├── config.py                    # Single source of truth for models, provider, and token budgets
├── llm_provider.py              # Shared Groq / Ollama client factory + max_tokens_kwarg()
├── text_cleanup.py              # Shared <think> reasoning-tag stripper
├── ingest.py                    # End-to-end ingestion CLI & library entrypoint
├── inspect_db.py                # CLI helper to inspect Chroma blocks and summary stats
├── Modelfile                    # Custom Ollama model (qwen2.5vl:7b, num_ctx 8192)
├── requirements.txt             # Python dependencies (docling-slim, chromadb, etc.)
├── packages.txt                 # System package hint for Streamlit Cloud (libgl1)
├── .streamlit/config.toml       # Streamlit light theme configuration
├── .github/workflows/tests.yml  # GitHub Actions CI for offline unit tests
├── ingestion/
│   ├── parser.py                # Docling PDF parser, PageBlock, dedup, native captions, scaling
│   └── visual_processor.py      # Selective vision captioning, retries, incremental cache
├── storage/
│   ├── vector_store.py          # Embedded Chroma persistence & search
│   └── bm25_store.py            # Pickled per-doc & combined (_all) BM25 index cache
├── retrieval/
│   └── hybrid_retriever.py      # BM25 + BGE cosine + RRF + CrossEncoder reranker
├── generation/
│   └── generator.py             # Query condensing, budget trimming, multimodal generation
├── ui/
│   └── app.py                   # Streamlit app (upload, library, live stages, chat, evidence)
└── tests/
    ├── eval.py                  # End-to-end 6-case evaluation (retrieval hit-rate + answer check)
    ├── make_sample_pdf.py       # Generates tests/sample.pdf (text + table + bar chart)
    ├── make_5page_pdf.py        # Generates tests/five_pages.pdf (multi-page, 3 chart types)
    ├── sample.pdf               # Pre-generated 1-page sample PDF
    ├── five_pages.pdf           # Pre-generated 5-page sample PDF
    ├── irs_1040.pdf             # Real-world complex layout test PDF
    ├── _sample_chart.png        # Chart asset used by sample.pdf
    ├── test_bm25_store.py       # Unit tests: BM25 cache build/load/invalidate
    ├── test_generator.py        # Unit tests: retries, condensing, truncation, image caps
    ├── test_hybrid_retriever.py # Unit tests: RRF fusion math
    ├── test_llm_provider.py     # Subprocess-isolated tests for Groq/Ollama selection
    ├── test_parser.py           # Unit tests: PageBlock, dedup, native captions, scaling
    └── test_vector_store.py     # Unit tests: Chroma row shape & deletion
```

---

## Quickstart (How to Run)

### 1. Install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

> First run downloads local model weights (Docling layout models, `BAAI/bge-large-en-v1.5`, and `BAAI/bge-reranker-v2-m3`) — a few GB total, one-time.

### 2. Configure an LLM provider

**Option A — Groq (default, free tier):**
Create a `.env` file in the project root with a free key from [console.groq.com/keys](https://console.groq.com/keys):

```text
GROQ_API_KEY=your_key_here
```

**Option B — Local Ollama (zero rate limits):**

```bash
ollama pull qwen2.5vl:7b
ollama create qwen2.5vl-8k -f Modelfile
```

Then set `LLM_PROVIDER = "ollama"` in `config.py`. *(Note: `ui/app.py` currently checks that `GROQ_API_KEY` is non-empty on startup, so when using Ollama with the Streamlit UI set a placeholder value such as `GROQ_API_KEY=unused` in `.env`.)*

### 3. Run the Streamlit UI (recommended)

```bash
streamlit run ui/app.py
```

1. Upload a PDF from the sidebar (sanitized filename + SHA-256 duplicate detection).
2. Open the **Library** tab and click **Read it** to run ingestion with live stage progress.
3. Open the **Chat** tab, choose a specific document or **All documents**, and ask questions. Each response renders a **Sources** evidence strip with block type tags, reranker scores, page numbers, and real cropped images.

### 4. Run via CLI

```bash
# Optional: regenerate the 1-page mixed-content sample PDF (text + table + chart)
python tests/make_sample_pdf.py

# Full ingestion pipeline: parse -> caption -> compress -> embed -> Chroma + BM25 cache
python ingest.py tests/sample.pdf

# Inspect what is stored in Chroma
python inspect_db.py --stats
python inspect_db.py sample

# Test hybrid retrieval only (no LLM generation call)
python -m retrieval.hybrid_retriever "how did engineering headcount change?" sample

# Ask a question end-to-end
python -m generation.generator "how did engineering headcount change?" sample
```

---

## Testing & Evaluation

Testing is split into two layers:

### Unit Tests (offline, no models or API key required)

Run automatically in CI on pushes/PRs to `main` via `.github/workflows/tests.yml`:

```bash
pytest tests/test_hybrid_retriever.py tests/test_parser.py tests/test_generator.py tests/test_bm25_store.py tests/test_vector_store.py -v
```

Covers RRF fusion math, `PageBlock` ID generation, crop deduplication, native caption matching, `<think>`-tag stripping, retry/backoff logic, image attachment caps, table-safe truncation, BM25 cache lifecycle, and Chroma deletion/row-shape guarantees.

You can also run the provider-selection tests manually (uses subprocess isolation and temporarily swaps `LLM_PROVIDER` in `config.py`):

```bash
pytest tests/test_llm_provider.py -v
```

### End-to-End Evaluation (`tests/eval.py`)

Runs 6 labeled questions against an ingested `sample` document (`tests/sample.pdf`) and reports two metrics independently so retrieval bugs and generation bugs are never conflated:

1. **Retrieval hit-rate** — did the expected block type (`text` / `table` / `image`) appear in the top-6 retrieved results?
2. **Answer correctness** — did the final answer include the expected factual keywords?

```bash
python ingest.py tests/sample.pdf
python -m tests.eval
```

Previously recorded evaluation result on `tests/sample.pdf`: **6/6 retrieval hits (100%)** and **6/6 answer correctness (100%)**.

---

## Known Limitations & Roadmap

### Current Limitations
- **No OCR fallback** (`do_ocr=False`): fully scanned or image-only PDFs with no embedded text layer are not readable.
- **Scale validation gap**: Docling parsing has been tested against the IRS 1040 instructions booklet (100+ pages, 3,602 blocks: 3,380 text, 42 tables, 180 images), while full end-to-end captioning/embedding/querying has only been benchmarked on the smaller sample documents.
- **UI startup key check**: `ui/app.py` checks `GROQ_API_KEY` unconditionally even when `LLM_PROVIDER = "ollama"`.
- **BM25 cache growth**: `bm25_cache/` creates one `.pkl` per ingested document with no automatic size cap or expiry (pruned only on document deletion).
- **Caption caching is resumable, embedding/upsert is not**: interrupting `ingest.py` preserves generated captions in `storage/_caption_cache.json`, though parsing/embedding/upsert re-run on retry.

### Roadmap
- [x] Verify parser against a real complex PDF (IRS 1040 — 3,602 blocks classified)
- [x] Unit test suite + GitHub Actions CI
- [x] Streamlit demo UI (library, live stages, chat, evidence strip)
- [x] Persisted per-doc and combined BM25 index caches
- [ ] Run and benchmark full end-to-end ingestion/QA on large real-world PDFs
- [ ] Make UI startup check provider-aware for Ollama mode
- [ ] Dockerfile for one-command setup
- [ ] Fully resumable / incremental ingestion
- [ ] Agentic layer on top of the hybrid retrieval pipeline
