"""
PDF parser — uses Docling for layout-aware, self-hosted document parsing.
Classifies content into text, table, and image blocks, matching the same
PageBlock structure the rest of the pipeline expects.

Why Docling over PyMuPDF: Docling uses local ML models for layout
detection and table structure recognition (better accuracy on complex
layouts and merged-cell tables), while still running entirely on your
own machine — no API calls, no documents leaving your machine, no
per-page cost. This matters if you're working with sensitive/client
documents in a compliance-sensitive or air-gapped environment, where a
cloud-based parser (e.g. LlamaParse) wouldn't be usable at all.

Model weights download once on first run (a few hundred MB), then every
future run is fully local and free — same pattern as the embedding and
reranker models elsewhere in this pipeline.

NOTE: this rewrite is based on Docling's current documented API
(v2.118.1) but has not been run end-to-end in this environment due to
sandbox network restrictions blocking the model download. Test it
against tests/sample.pdf as the first step before relying on it.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal
import re
import hashlib

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling_core.types.doc import PictureItem, TableItem, TextItem

BlockType = Literal["text", "table", "image"]

# Matches document-native captions like "Figure 3:", "Fig. 3.", "Table 4 —"
# — the wording an author already wrote, sitting right next to their own
# figure/table. Deliberately narrow (this exact convention) rather than
# broad/fuzzy: a false match would silently attach the wrong text to an
# image, which is worse than just falling back to AI captioning for the
# minority of figures that don't follow this convention.
NATIVE_CAPTION_PATTERN = re.compile(r"^(figure|fig\.?|table)\s+\d+", re.IGNORECASE)


@dataclass
class PageBlock:
    doc_id: str
    page_num: int
    block_type: BlockType
    bbox: tuple  # (x0, y0, x1, y1)
    text: str = ""              # populated for text/table blocks; the DISPLAY content
    image_path: str = ""        # populated for image/table-crop blocks
    embedding_text: str = ""    # what actually gets embedded; defaults to .text if unset
    needs_caption: bool = True  # False once a native document caption was found nearby —
                                 # tells visual_processor.py to skip the LLM call entirely
    block_id: str = field(default="")

    def __post_init__(self):
        if not self.block_id:
            self.block_id = f"{self.doc_id}_p{self.page_num}_{self.block_type}_{int(self.bbox[0])}_{int(self.bbox[1])}"

    def text_for_embedding(self) -> str:
        return self.embedding_text if self.embedding_text else self.text


def _bbox_tuple(item) -> tuple:
    """Extract (x0,y0,x1,y1) from a Docling item's provenance, if present."""
    if not getattr(item, "prov", None):
        return (0, 0, 0, 0)
    bbox = item.prov[0].bbox
    return (bbox.l, bbox.t, bbox.r, bbox.b)


def _page_num(item, default: int = 1) -> int:
    if not getattr(item, "prov", None):
        return default
    return item.prov[0].page_no


def _deduplicate_crops(blocks: list[PageBlock]) -> int:
    """
    Long documents often repeat the exact same image across many pages
    — a company logo in every header, a template diagram reused in
    multiple sections. Right now, each occurrence gets its own crop
    file and would get captioned separately. This finds true
    byte-identical duplicates via content hash and collapses them: all
    duplicate blocks get repointed to ONE canonical crop file (the
    redundant physical files are deleted), keeping their own separate
    block_id and position in the document — they're still distinct,
    findable blocks, they just no longer waste disk space or a
    redundant captioning call.

    Deliberately does this at the SOURCE (here, once, at parse time)
    rather than in visual_processor.py's captioning logic. Its existing
    cache is keyed by image_path — once duplicate blocks share the same
    path, that cache automatically recognizes them as already-captioned,
    with zero changes needed there.

    Only exact byte-for-byte duplicates count (a real repeated image,
    not just a visually similar one) — deliberately conservative, so
    this never risks merging two genuinely different charts that happen
    to look alike.

    Returns how many blocks got repointed to an existing duplicate, for
    visibility into real savings (see the print in parse_pdf below).
    """
    seen_hashes: dict[str, str] = {}  # content hash -> canonical image_path
    duplicate_count = 0

    for block in blocks:
        if block.block_type not in ("table", "image") or not block.image_path:
            continue

        path = Path(block.image_path)
        if not path.exists():
            continue

        with open(path, "rb") as f:
            content_hash = hashlib.sha256(f.read()).hexdigest()

        if content_hash in seen_hashes:
            canonical_path = seen_hashes[content_hash]
            if block.image_path != canonical_path:
                path.unlink()  # remove the redundant physical file
                block.image_path = canonical_path
                duplicate_count += 1
        else:
            seen_hashes[content_hash] = block.image_path

    return duplicate_count


def _apply_native_captions(blocks: list[PageBlock]) -> int:
    """
    Checks the text block immediately before AND after each table/image
    block for a native document caption ("Figure 3: ...", "Table 4 —
    ..."). If found, uses that real, author-written text as the block's
    caption directly — needs_caption becomes False, and
    visual_processor.py will skip the LLM call for it entirely.

    Why check both neighbors, not just one: figure captions
    conventionally sit BELOW the figure; table captions/titles often sit
    ABOVE the table. Checking one direction only would miss half the
    real cases.

    blocks must already be in document reading order (true here — Docling
    iterates in reading order, and parse_pdf appends in that same order)
    for "immediately before/after" to mean anything.

    Returns how many blocks got a native caption, purely for visibility
    (see ingest.py's print of this number) — this is the actual, direct
    measure of how many Groq API calls this feature avoided.
    """
    matched_count = 0

    for i, block in enumerate(blocks):
        if block.block_type not in ("table", "image"):
            continue

        candidate_indices = [i + 1, i - 1]  # check after first (more common), then before
        for j in candidate_indices:
            if 0 <= j < len(blocks) and blocks[j].block_type == "text":
                candidate_text = blocks[j].text.strip()
                if NATIVE_CAPTION_PATTERN.match(candidate_text):
                    if block.block_type == "table":
                        # Keep the markdown table data intact, attach the
                        # real caption the same way an AI one would be —
                        # visual_processor.py's format, so nothing else
                        # downstream needs to know the difference.
                        block.text = f"{block.text}\n\nDescription: {candidate_text}"
                    else:  # image
                        block.text = candidate_text
                    block.needs_caption = False
                    matched_count += 1
                    break  # found one — don't also check the other neighbor

    return matched_count


def downscale_crop_for_storage(image_path: str, scale: float = 0.5) -> dict:
    """
    Shrinks a saved crop image IN PLACE to reduce long-term storage cost.

    Call this AFTER captioning has already read the full-resolution version
    (visual_processor.py needs full detail to caption accurately) — this
    only reduces what stays on disk afterward, for display at generation
    time and any future re-reads. Never call this before captioning, or
    caption quality will silently degrade.

    Real measurement (not a guess): for chart/table-style crops, resizing
    to half resolution (still PNG) ran ~40-55% smaller than the original.
    Switching to JPEG on top of that made barely any difference — PNG's
    lossless compression already handles flat colors/sharp text well;
    JPEG is built for photographic gradients, not this kind of content.
    So this only changes resolution, not file format.

    Returns {"before_bytes": int, "after_bytes": int} so callers can
    report actual space saved across a whole ingestion run.
    """
    from PIL import Image

    path = Path(image_path)
    before_bytes = path.stat().st_size

    img = Image.open(path)
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    resized = img.resize(new_size)
    resized.save(path, "PNG", optimize=True)

    after_bytes = path.stat().st_size
    return {"before_bytes": before_bytes, "after_bytes": after_bytes}


def parse_pdf(pdf_path: str, crop_output_dir: str | None = None) -> list[PageBlock]:
    """
    Parse a PDF into classified blocks using Docling's layout-aware pipeline.

    Returns a flat list of PageBlock objects, ready to be routed the same
    way as before: text -> text embedding pipeline, table/image -> visual
    captioning pipeline (ingestion/visual_processor.py).
    """
    if crop_output_dir is None:
        # Default to <project_root>/crops, NOT a path relative to whatever
        # directory the caller happens to be running from — a relative
        # "./crops" default silently breaks if this is ever invoked from
        # a different working directory (e.g. a script or cron job run
        # from elsewhere), since crop file paths get stored in Chroma and
        # must stay valid at retrieval time too, not just at ingest time.
        crop_output_dir = str(Path(__file__).parent.parent / "crops")

    doc_id = Path(pdf_path).stem
    crop_dir = Path(crop_output_dir) / doc_id
    crop_dir.mkdir(parents=True, exist_ok=True)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.generate_page_images = True       # required for TableItem.get_image() to work
    pipeline_options.generate_picture_images = True    # crop pictures, not full pages
    pipeline_options.images_scale = 2.0                # resolution for crops
    pipeline_options.do_table_structure = True         # enables table structure recognition

    # OCR reads text out of scanned/photographed pages with no real text
    # layer — genuinely useful for that case, but not needed for digital
    # PDFs with real, selectable text (every document this project has
    # actually been tested against). Explicitly disabled: OCR's engine
    # (RapidOCR) depends on standard opencv-python, which needs system
    # graphics libraries (libGL, libgthread) that a headless cloud
    # server doesn't have — this was the direct cause of repeated
    # crashes on Streamlit Cloud, even after switching to
    # opencv-python-headless (pip installed both variants side by side;
    # which one's files actually loaded at runtime wasn't reliably
    # deterministic across container rebuilds). Disabling OCR means that
    # code path never runs at all, sidestepping the conflict entirely
    # rather than continuing to fight package installation order.
    # Honest tradeoff: a genuinely scanned/photographed page would no
    # longer be readable — deliberately out of scope for now, not lost
    # silently.
    pipeline_options.do_ocr = False

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )
    result = converter.convert(pdf_path)
    doc = result.document

    blocks: list[PageBlock] = []
    table_idx = 0
    picture_idx = 0

    for item, _level in doc.iterate_items():
        if isinstance(item, TableItem):
            page_no = _page_num(item)
            bbox = _bbox_tuple(item)
            md = item.export_to_markdown(doc)

            crop_path = crop_dir / f"p{page_no}_table_{table_idx}.png"
            table_idx += 1
            try:
                img = item.get_image(doc)
                img.save(crop_path)
                image_path = str(crop_path)
            except Exception as e:
                print(f"[warn] table image crop failed on page {page_no}: {e}")
                image_path = ""

            blocks.append(PageBlock(
                doc_id=doc_id, page_num=page_no, block_type="table",
                bbox=bbox, text=md, image_path=image_path,
            ))

        elif isinstance(item, PictureItem):
            page_no = _page_num(item)
            bbox = _bbox_tuple(item)

            crop_path = crop_dir / f"p{page_no}_img_{picture_idx}.png"
            picture_idx += 1
            try:
                img = item.get_image(doc)
                img.save(crop_path)
                image_path = str(crop_path)
            except Exception as e:
                print(f"[warn] picture image crop failed on page {page_no}: {e}")
                image_path = ""
                continue  # no usable image -> skip, nothing to caption

            blocks.append(PageBlock(
                doc_id=doc_id, page_num=page_no, block_type="image",
                bbox=bbox, text="", image_path=image_path,
            ))

        elif isinstance(item, TextItem):
            if not item.text or not item.text.strip():
                continue
            page_no = _page_num(item)
            bbox = _bbox_tuple(item)
            blocks.append(PageBlock(
                doc_id=doc_id, page_num=page_no, block_type="text",
                bbox=bbox, text=item.text.strip(),
            ))

    visual_count = sum(1 for b in blocks if b.block_type in ("table", "image"))

    duplicate_count = _deduplicate_crops(blocks)
    if visual_count > 0 and duplicate_count > 0:
        print(f"  -> {duplicate_count}/{visual_count} tables/images were exact duplicates "
              f"of an already-seen one — reused the same crop, no extra storage or captioning.")

    native_caption_count = _apply_native_captions(blocks)
    if visual_count > 0:
        print(f"  -> {native_caption_count}/{visual_count} tables/images already had a "
              f"native document caption — skipping the LLM call for those.")

    return blocks


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python parser.py <path_to_pdf>")
        sys.exit(1)

    result = parse_pdf(sys.argv[1])
    print(f"\nParsed {len(result)} blocks:")
    counts = {}
    for b in result:
        counts[b.block_type] = counts.get(b.block_type, 0) + 1
    for k, v in counts.items():
        print(f"  {k}: {v}")