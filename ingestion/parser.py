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

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling_core.types.doc import PictureItem, TableItem, TextItem

BlockType = Literal["text", "table", "image"]


@dataclass
class PageBlock:
    doc_id: str
    page_num: int
    block_type: BlockType
    bbox: tuple  # (x0, y0, x1, y1)
    text: str = ""              # populated for text/table blocks; the DISPLAY content
    image_path: str = ""        # populated for image/table-crop blocks
    embedding_text: str = ""    # what actually gets embedded; defaults to .text if unset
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


def parse_pdf(pdf_path: str, crop_output_dir: str = "./crops") -> list[PageBlock]:
    """
    Parse a PDF into classified blocks using Docling's layout-aware pipeline.

    Returns a flat list of PageBlock objects, ready to be routed the same
    way as before: text -> text embedding pipeline, table/image -> visual
    captioning pipeline (ingestion/visual_processor.py).
    """
    doc_id = Path(pdf_path).stem
    crop_dir = Path(crop_output_dir) / doc_id
    crop_dir.mkdir(parents=True, exist_ok=True)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.generate_page_images = True       # required for TableItem.get_image() to work
    pipeline_options.generate_picture_images = True   # crop pictures, not full pages
    pipeline_options.images_scale = 2.0                # resolution for crops
    pipeline_options.do_table_structure = True         # enables table structure recognition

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