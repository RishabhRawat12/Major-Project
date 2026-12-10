"""Fetch selected official documentation sections and build the ChromaDB vector store."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PATHS, ensure_directories
from src.doc_fetcher import fetch_official_docs
from src.ingestion import KnowledgeBase


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch selected official docs and index into FAISS vector store.")
    parser.add_argument("--overwrite-fetch", action="store_true", help="Re-download HTML doc sections.")
    parser.add_argument("--reset-db", action="store_true", help="Reset vector index before indexing.")
    args = parser.parse_args()

    ensure_directories()
    print("[1/2] Fetching and cleaning selected official documentation sections...")
    manifest = fetch_official_docs(overwrite=args.overwrite_fetch)

    ok_count = sum(1 for item in manifest if item.get("status") == "ok")
    fail_items = [item for item in manifest if item.get("status") != "ok"]
    print(f"Fetched & cleaned: {ok_count}/{len(manifest)} sections.")
    for item in fail_items:
        print(f"  WARNING [{item['doc_id']}] {item['source_url']} -> {item['status']}")

    print("[2/2] Chunking and indexing into FAISS vector store...")
    kb = KnowledgeBase()
    stats = kb.ingest_clean_official_docs(reset=args.reset_db)
    print(
        f"Done! Documents indexed: {stats['documents_indexed']}, "
        f"Chunks indexed: {stats['chunks_indexed']}, "
        f"Total in Vector DB: {stats['collection_total']}"
    )
    print(f"Clean docs saved at: {PATHS.clean_docs_dir}")
    print(f"Vector DB persisted at: {PATHS.vector_db_dir}")


if __name__ == "__main__":
    main()
