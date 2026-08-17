"""
Peek inside your Chroma database — see what's actually stored, without
guessing from the UI. Useful while you're learning how the pipeline works.

Run: python inspect_db.py                 -> shows every block, full detail
     python inspect_db.py sample          -> only blocks from doc_id="sample"
     python inspect_db.py --stats         -> summary counts, no detail
     python inspect_db.py sample --stats  -> summary counts for one doc
"""

import sys
from storage.vector_store import get_collection


def show_stats(doc_id: str | None = None):
    collection = get_collection()
    where = {"doc_id": doc_id} if doc_id else None
    results = collection.get(where=where, include=["metadatas"])

    metas = results["metadatas"]
    per_doc = {}
    per_type = {"text": 0, "table": 0, "image": 0}

    for m in metas:
        per_doc[m["doc_id"]] = per_doc.get(m["doc_id"], 0) + 1
        per_type[m["block_type"]] = per_type.get(m["block_type"], 0) + 1

    print(f"\nTotal blocks in Chroma: {collection.count()}")
    if doc_id:
        print(f"Filtered to doc_id={doc_id!r}: {len(metas)} block(s)")
    print()
    print("By document:")
    for d, count in sorted(per_doc.items()):
        print(f"  {d:30s} {count}")
    print()
    print("By type:")
    for t, count in per_type.items():
        print(f"  {t:10s} {count}")
    print()


def inspect(doc_id: str | None = None):
    collection = get_collection()

    where = {"doc_id": doc_id} if doc_id else None
    results = collection.get(where=where, include=["documents", "metadatas", "embeddings"])

    ids = results["ids"]
    docs = results["documents"]
    metas = results["metadatas"]
    embeddings = results.get("embeddings")

    print(f"\nTotal blocks in Chroma: {collection.count()}")
    print(f"Showing: {len(ids)} block(s){f' for doc_id={doc_id!r}' if doc_id else ''}\n")
    print("=" * 70)

    for i, (block_id, content, meta) in enumerate(zip(ids, docs, metas)):
        print(f"block_id:    {block_id}")
        print(f"doc_id:      {meta['doc_id']}")
        print(f"page:        {meta['page_num']}")
        print(f"type:        {meta['block_type']}")
        print(f"image_path:  {meta['image_path'] or '(none — text block)'}")
        print(f"content:     {content[:150]}{'...' if len(content) > 150 else ''}")
        if embeddings is not None and len(embeddings) > i:
            vec = embeddings[i]
            print(f"embedding:   [{vec[0]:.4f}, {vec[1]:.4f}, {vec[2]:.4f}, ... ] ({len(vec)} dimensions)")
        print("-" * 70)


if __name__ == "__main__":
    args = sys.argv[1:]
    stats_only = "--stats" in args
    doc_id_args = [a for a in args if a != "--stats"]
    doc_id = doc_id_args[0] if doc_id_args else None

    if stats_only:
        show_stats(doc_id)
    else:
        inspect(doc_id)