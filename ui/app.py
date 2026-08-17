"""
Hybrid Vision RAG — UI

Calm and soft, but alive: real live progress while a document is being
read (not a fake spinner — actual pipeline stages), a little celebration
when it's ready, and a bit of personality in the small moments.

Two views:
  - Library: every uploaded PDF as a clear card — name, upload time, size,
    status, and (once ingested) how many pieces of it are searchable.
  - Chat: ask questions, see grounded answers with an evidence strip
    showing the actual retrieved blocks (text/table/image, scored, with
    real cropped images for tables/charts).

Run: streamlit run ui/app.py    (from the project root)
"""

import sys
import os
import re
import json
import random
import hashlib
import shutil
from pathlib import Path
from datetime import datetime

import streamlit as st

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ingest import ingest
from generation.generator import answer_question
from storage.vector_store import delete_by_doc_id
from storage.bm25_store import invalidate as invalidate_bm25, invalidate_all_documents_cache as invalidate_all_documents_bm25_cache

UPLOAD_DIR = PROJECT_ROOT / "uploaded_pdfs"
METADATA_PATH = UPLOAD_DIR / "_metadata.json"
UPLOAD_DIR.mkdir(exist_ok=True)
CROPS_DIR = PROJECT_ROOT / "crops"

THINKING_MESSAGES = [
    "Reading between the lines...",
    "Peeking at the charts...",
    "Untangling the tables...",
    "Following the evidence...",
    "Cross-checking the pages...",
    "Connecting the dots...",
]

STAGE_LABELS = {
    "parsing": "📖 Reading the pages",
    "captioning": "🔍 Looking closely at tables & charts",
    "compressing": "🗜️ Tidying up storage space",
    "embedding": "🧵 Weaving it into memory",
    "storing": "📦 Tucking it into your library",
    "done": "✨ Ready",
}


# ---------------------------------------------------------------- storage --

def load_metadata() -> dict:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text())
    return {}


def save_metadata(meta: dict):
    METADATA_PATH.write_text(json.dumps(meta, indent=2))


def format_size(num_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1024:
            return f"{num_bytes:.0f}{unit}" if unit == "B" else f"{num_bytes:.1f}{unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f}TB"


def format_time(iso_str: str) -> str:
    dt = datetime.fromisoformat(iso_str)
    return dt.strftime("%b %d, %H:%M")


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(name: str) -> str:
    """
    Cleans an uploaded filename before it's ever used as a filesystem path
    component. Defends against:
      - path traversal (someone naming a file "../../something.pdf")
      - path separators embedded in the name
      - control characters / null bytes
      - a name that sanitizes down to nothing
    Low real risk for personal local use, but a filename is untrusted
    input the moment it comes from a browser upload, so it shouldn't be
    trusted blindly just because this is a small personal tool.
    """
    # Path(...).name strips any directory components entirely — "../x.pdf"
    # becomes just "x.pdf", so traversal has nothing left to exploit.
    name = Path(name).name

    # Replace characters that are unsafe or meaningless in a filename
    # (path separators, Windows-reserved characters, control chars).
    name = re.sub(r'[/\\:*?"<>|\x00-\x1f]', "_", name)

    name = name.strip().lstrip(".")  # no leading dots (hidden files) or stray whitespace

    if not name:
        name = "document.pdf"

    return name


def delete_document(filename: str, meta: dict):
    """
    Fully removes a document: its uploaded file, its cropped table/image
    images, its blocks in Chroma (if it was ever ingested), its cached
    BM25 index, and its metadata entry. Without removing the Chroma
    blocks and BM25 cache specifically, a "deleted" document would keep
    silently answering questions forever — the UI would just stop
    listing it while its content stayed searchable.
    """
    info = meta.get(filename, {})
    doc_id = info.get("doc_id", Path(filename).stem)

    # 1. Remove from Chroma (only meaningful if it was ever ingested, but
    #    harmless — and cheap — to call regardless of status)
    delete_by_doc_id(doc_id)

    # 2. Remove its BM25 cache (this doc's own index, plus the combined
    #    "all documents" index, since the corpus just changed)
    invalidate_bm25(doc_id)
    invalidate_all_documents_bm25_cache()

    # 3. Remove the uploaded PDF itself
    pdf_path = UPLOAD_DIR / filename
    if pdf_path.exists():
        pdf_path.unlink()

    # 4. Remove its cropped table/image files
    doc_crops_dir = CROPS_DIR / doc_id
    if doc_crops_dir.exists():
        shutil.rmtree(doc_crops_dir)

    # 5. Remove the metadata entry
    meta.pop(filename, None)
    save_metadata(meta)


def render_evidence(evidence: list):
    """Shows the retrieved blocks that grounded an answer — quietly:
    small tagged cards, real images for table/chart evidence."""
    if not evidence:
        return
    st.markdown('<div class="evidence-label">Sources</div>', unsafe_allow_html=True)

    cols = st.columns(min(len(evidence), 5))
    for i, block in enumerate(evidence[:5]):
        with cols[i % len(cols)]:
            tag_class = {"text": "tag-text", "table": "tag-table", "image": "tag-image"}.get(block["block_type"], "tag-text")
            score = block.get("score")
            score_str = f"{score:.2f}" if isinstance(score, (int, float)) else "—"

            st.markdown(f"""
            <div class="evidence-card">
                <span class="evidence-tag {tag_class}">{block["block_type"]}</span>
                <span class="evidence-score">{score_str}</span>
                <div class="evidence-content">p{block["page_num"]} · {block["content"][:80]}</div>
            </div>
            """, unsafe_allow_html=True)

            img_path = block.get("image_path")
            if img_path and Path(img_path).exists():
                st.image(img_path, use_container_width=True)


# ---------------------------------------------------------------- page --

st.set_page_config(page_title="Hybrid Vision RAG", page_icon="🌿", layout="wide")

if not os.environ.get("GROQ_API_KEY"):
    st.error(
        "**GROQ_API_KEY isn't set.** This app can't read documents or answer "
        "questions without it.\n\n"
        "1. Get a free key at [console.groq.com/keys](https://console.groq.com/keys) "
        "(no credit card needed)\n"
        "2. Create a file named `.env` in the project root with:\n"
        "   ```\n   GROQ_API_KEY=your_key_here\n   ```\n"
        "3. Restart the app"
    )
    st.stop()

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Quicksand:wght@500;600;700&family=Nunito+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">

<style>
:root {
    --bg: #FAF8F4;
    --surface: #FFFFFF;
    --surface-soft: #F3EFE8;
    --text: #4A463F;
    --text-muted: #9C958C;
    --accent-sage: #8FAE93;
    --accent-blush: #E8B4A8;
    --accent-sky: #A8C5D6;
    --border: #EDE8DF;
    --shadow: 0 2px 12px rgba(74, 70, 63, 0.06);
    --shadow-hover: 0 8px 24px rgba(74, 70, 63, 0.12);
}

.stApp { background: var(--bg); }

html, body, [class*="css"] {
    font-family: 'Nunito Sans', sans-serif;
    color: var(--text);
}

h1, h2, h3, h4, h5 { font-family: 'Quicksand', sans-serif !important; font-weight: 600 !important; letter-spacing: -0.01em; color: var(--text) !important; }

/* ---- header ---- */
.app-header {
    display: flex; align-items: baseline; gap: 12px;
    padding: 8px 0 22px 0; border-bottom: 1px solid var(--border); margin-bottom: 28px;
}
.app-header .glyph { font-size: 1.5rem; display: inline-block; animation: sway 3.5s ease-in-out infinite; }
@keyframes sway {
    0%, 100% { transform: rotate(-4deg); }
    50% { transform: rotate(4deg); }
}
.app-header h1 { font-size: 1.6rem; margin: 0; color: var(--text); }
.app-header .tagline {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
    color: var(--text-muted); margin-left: auto;
}

/* ---- tabs ---- */
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: transparent; }
.stTabs [data-baseweb="tab"] {
    font-family: 'Quicksand', sans-serif; font-weight: 600; font-size: 0.95rem;
    color: var(--text-muted); border-radius: 10px 10px 0 0; padding: 8px 18px;
}
.stTabs [aria-selected="true"] { color: var(--accent-sage) !important; }

/* ---- library cards, with a gentle hover lift for interactivity ---- */
.doc-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 18px 20px; margin-bottom: 14px;
    box-shadow: var(--shadow); position: relative; overflow: hidden;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.doc-card:hover { transform: translateY(-3px); box-shadow: var(--shadow-hover); }
.doc-name { font-family: 'Quicksand', sans-serif; font-weight: 600; font-size: 1rem;
    margin-bottom: 6px; color: var(--text); }
.doc-meta { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
    color: var(--text-muted); display: flex; gap: 14px; margin-bottom: 8px; }
.status-badge {
    font-family: 'Nunito Sans', sans-serif; font-weight: 600; font-size: 0.72rem;
    padding: 4px 12px; border-radius: 20px; display: inline-block;
}
.status-ingested { background: rgba(143,174,147,0.18); color: #5E8264; }
.status-scanning { background: rgba(232,180,168,0.22); color: #C17A64; }
.status-uploaded { background: rgba(168,197,214,0.2); color: #5E8399; }
.block-count { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
    color: var(--accent-sage); margin-top: 6px; }

/* ---- upload zone ---- */
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface-soft) !important; border: 1.5px dashed var(--accent-sage) !important;
    border-radius: 16px !important;
}

/* ---- stats strip ---- */
.stats-strip { display: flex; gap: 24px; margin-bottom: 20px; }
.stat-pill {
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 12px 18px; box-shadow: var(--shadow); flex: 1;
}
.stat-number { font-family: 'Quicksand', sans-serif; font-weight: 700; font-size: 1.4rem; color: var(--accent-sage); }
.stat-label { font-size: 0.75rem; color: var(--text-muted); }

/* ---- evidence strip ---- */
.evidence-label {
    font-family: 'Quicksand', sans-serif; font-weight: 600; font-size: 0.78rem;
    color: var(--text-muted); margin: 16px 0 10px 0;
}
.evidence-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 12px 14px; box-shadow: var(--shadow);
    transition: transform 0.2s ease;
}
.evidence-card:hover { transform: translateY(-2px); }
.evidence-tag {
    font-family: 'Nunito Sans', sans-serif; font-weight: 600; font-size: 0.65rem;
    padding: 2px 9px; border-radius: 20px; display: inline-block; margin-bottom: 6px;
}
.tag-text { background: rgba(168,197,214,0.2); color: #5E8399; }
.tag-table { background: rgba(232,180,168,0.22); color: #C17A64; }
.tag-image { background: rgba(143,174,147,0.18); color: #5E8264; }
.evidence-score { font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem;
    color: var(--text-muted); float: right; }
.evidence-content { font-size: 0.76rem; color: var(--text-muted);
    line-height: 1.45; margin-top: 4px; }

section[data-testid="stSidebar"] { background: var(--surface-soft); border-right: 1px solid var(--border); }
[data-testid="stChatMessage"] { background: var(--surface); border-radius: 16px; border: 1px solid var(--border); }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
    <span class="glyph">🌿</span>
    <h1>Hybrid Vision RAG</h1>
    <span class="tagline">docling · bge · chroma · groq</span>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------- sidebar --

with st.sidebar:
    st.markdown("#### Add a document")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
    if uploaded is not None:
        meta = load_metadata()
        file_bytes = bytes(uploaded.getbuffer())
        new_hash = file_hash(file_bytes)
        safe_name = sanitize_filename(uploaded.name)

        # Has this exact content already been uploaded (under any filename)?
        already_have = any(info.get("content_hash") == new_hash for info in meta.values())

        if already_have:
            st.info(f"'{safe_name}' looks identical to a document already in your library — skipped.")
        else:
            target_name = safe_name
            if target_name in meta:
                # Same filename, but different content (verified above, since
                # already_have was False) — don't silently drop it or
                # overwrite the existing file. Give it a new name instead.
                stem, suffix = Path(target_name).stem, Path(target_name).suffix
                counter = 2
                while target_name in meta:
                    target_name = f"{stem} ({counter}){suffix}"
                    counter += 1
                st.info(f"A different file named '{safe_name}' is already in your library — saved this one as '{target_name}'.")

            dest = UPLOAD_DIR / target_name
            with open(dest, "wb") as f:
                f.write(file_bytes)
            meta[target_name] = {
                "uploaded_at": datetime.now().isoformat(),
                "size_bytes": dest.stat().st_size,
                "doc_id": Path(target_name).stem,
                "status": "uploaded",
                "content_hash": new_hash,
            }
            save_metadata(meta)
            st.rerun()

    st.markdown("---")
    meta = load_metadata()
    n = len(meta)
    st.caption(f"🗂️ {n} document{'s' if n != 1 else ''} in your library" if n else "Your library is waiting to be filled 🌱")


# ------------------------------------------------------------------ tabs --

tab_chat, tab_library = st.tabs(["💬 Chat", "📚 Library"])


# ---------------------------------------------------------- library tab --

with tab_library:
    meta = load_metadata()

    if not meta:
        st.markdown("""
        <div style="text-align:center; padding: 60px 20px; color: var(--text-muted);">
            <div style="font-size: 2.5rem; margin-bottom: 12px;">📭</div>
            <p style="font-family: 'Quicksand', sans-serif; font-size: 1.1rem; color: var(--text);">Nothing here yet</p>
            <p>Upload a PDF from the sidebar and watch it come to life.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        ingested_count = sum(1 for i in meta.values() if i["status"] == "ingested")
        total_pieces = sum(i.get("total_blocks", 0) for i in meta.values() if i["status"] == "ingested")
        st.markdown(f"""
        <div class="stats-strip">
            <div class="stat-pill"><div class="stat-number">{len(meta)}</div><div class="stat-label">documents</div></div>
            <div class="stat-pill"><div class="stat-number">{ingested_count}</div><div class="stat-label">ready to search</div></div>
            <div class="stat-pill"><div class="stat-number">{total_pieces}</div><div class="stat-label">pieces indexed</div></div>
        </div>
        """, unsafe_allow_html=True)

        for filename, info in sorted(meta.items(), key=lambda kv: kv[1]["uploaded_at"], reverse=True):
            status = info["status"]
            badge_class = {"ingested": "status-ingested", "scanning": "status-scanning", "uploaded": "status-uploaded"}[status]

            col1, col2, col3 = st.columns([5, 1, 1])
            with col1:
                block_line = ""
                if status == "ingested" and info.get("total_blocks"):
                    block_line = f'<div class="block-count">✓ {info["total_blocks"]} pieces indexed and searchable</div>'
                st.markdown(f"""
                <div class="doc-card">
                    <div class="doc-name">{filename}</div>
                    <div class="doc-meta">
                        <span>📅 {format_time(info["uploaded_at"])}</span>
                        <span>💾 {format_size(info["size_bytes"])}</span>
                    </div>
                    <div class="status-badge {badge_class}">{status}</div>
                    {block_line}
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.write("")
                if status == "uploaded":
                    if st.button("Read it ✨", key=f"ingest_{filename}", use_container_width=True):
                        meta[filename]["status"] = "scanning"
                        save_metadata(meta)
                        st.rerun()
                elif status == "scanning":
                    # Always available, even mid-scan — if a previous attempt
                    # got interrupted (browser closed, connection dropped) and
                    # somehow never reached the except block, this is the
                    # escape hatch: nothing should ever be permanently stuck.
                    if st.button("↺ Reset", key=f"reset_{filename}", use_container_width=True):
                        meta[filename]["status"] = "uploaded"
                        save_metadata(meta)
                        st.rerun()
            with col3:
                st.write("")
                confirm_key = f"confirm_delete_{filename}"
                if st.session_state.get(confirm_key):
                    if st.button("Confirm 🗑️", key=f"confirm_btn_{filename}", use_container_width=True):
                        delete_document(filename, meta)
                        st.session_state.pop(confirm_key, None)
                        st.toast(f"Removed '{filename}' 🍃")
                        st.rerun()
                else:
                    if st.button("Delete", key=f"delete_{filename}", use_container_width=True):
                        st.session_state[confirm_key] = True
                        st.rerun()

            if status == "scanning":
                with st.status("Getting to know this document...", expanded=True) as status_box:
                    def on_stage(stage, detail):
                        status_box.update(label=STAGE_LABELS.get(stage, stage))
                        st.write(f"{STAGE_LABELS.get(stage, stage)} — {detail}")

                    try:
                        result = ingest(str(UPLOAD_DIR / filename), on_stage=on_stage)
                        status_box.update(label="✨ All set!", state="complete")
                        meta = load_metadata()
                        meta[filename]["status"] = "ingested"
                        meta[filename]["total_blocks"] = result["total"]
                        save_metadata(meta)
                        st.balloons()
                        st.rerun()
                    except Exception as e:
                        status_box.update(label="Hit a snag", state="error")
                        meta = load_metadata()
                        meta[filename]["status"] = "uploaded"
                        save_metadata(meta)
                        st.error(f"Couldn't finish reading this one: {e}")


# ------------------------------------------------------------- chat tab --

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    ingested_docs = [f for f, i in load_metadata().items() if i["status"] == "ingested"]

    if not ingested_docs:
        st.markdown("""
        <div style="text-align:center; padding: 60px 20px; color: var(--text-muted);">
            <div style="font-size: 2.5rem; margin-bottom: 12px;">💭</div>
            <p style="font-family: 'Quicksand', sans-serif; font-size: 1.1rem; color: var(--text);">Nothing to chat about yet</p>
            <p>Head to the Library tab, add a document, and let's talk about it.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        doc_options = ["All documents"] + [Path(f).stem for f in ingested_docs]
        selected = st.selectbox("Ask about", doc_options, label_visibility="collapsed")
        doc_id = None if selected == "All documents" else selected

        for msg in st.session_state.messages:
            avatar = "🌿" if msg["role"] == "assistant" else None
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("evidence"):
                    render_evidence(msg["evidence"])

        if question := st.chat_input("Ask a question about your documents..."):
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant", avatar="🌿"):
                with st.spinner(random.choice(THINKING_MESSAGES)):
                    result = answer_question(
                        question,
                        doc_id=doc_id,
                        history=st.session_state.messages[:-1],  # everything before this new question
                    )
                st.markdown(result["answer"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "evidence": result.get("sources_detail", []),
            })
            st.rerun()