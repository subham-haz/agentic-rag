"""
Document Ingestion Script
===========================

This script is the entry point for loading documents into the RAG system.
It reads files from a directory, chunks them, and indexes them into BOTH
retrieval backends:

    1. pgvector (dense/vector index): For semantic similarity search
    2. BM25 (sparse/keyword index):   For keyword matching search

The ingestion pipeline:

    ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
    │ Read     │────▶│  Chunk   │────▶│ Embed +  │────▶│ Build    │
    │ Files    │     │  Text    │     │ Store in │     │ BM25     │
    │ (.txt,   │     │ (800     │     │ pgvector │     │ Index    │
    │  .md)    │     │  chars)  │     │          │     │(in-memory)│
    └──────────┘     └──────────┘     └──────────┘     └──────────┘

Prerequisites:
    - PostgreSQL with pgvector extension must be running
      (start with: docker compose up -d db)
    - OpenAI API key must be set in .env file
      (needed for generating embeddings)

Usage:
    python scripts/ingest.py --path data/

    This will:
        1. Scan the 'data/' directory for .txt and .md files
        2. Split each file into ~800-character chunks with 120-char overlap
        3. Generate OpenAI embeddings for each chunk
        4. Store embeddings in pgvector for dense retrieval
        5. Build an in-memory BM25 index for sparse retrieval
"""

from __future__ import annotations

import argparse

from app.core.logging_config import configure_logging, get_logger
from app.rag.bm25_index import build_bm25
from app.rag.chunking import load_directory
from app.rag.vector_store import add_documents

logger = get_logger(__name__)


def main() -> None:
    """
    Main entry point for the ingestion script.

    Parses command-line arguments, loads and chunks documents from the
    specified directory, then indexes them into both the dense (pgvector)
    and sparse (BM25) retrieval backends.
    """
    # Initialize structured logging before any other operations
    configure_logging()

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG store.")
    parser.add_argument(
        "--path",
        default="data",
        help="Directory containing .txt/.md files to ingest (default: 'data')",
    )
    args = parser.parse_args()

    # Step 1: Load files from the directory and split into chunks
    docs = load_directory(args.path)
    if not docs:
        logger.warning("No documents found in %s", args.path)
        return

    # Step 2: Index chunks into pgvector (dense retrieval)
    # This calls the OpenAI API to generate embeddings for each chunk
    add_documents(docs)

    # Step 3: Build the BM25 index (sparse retrieval)
    # This tokenizes all chunks and builds the in-memory BM25 scoring model
    build_bm25(docs)

    logger.info("Ingestion complete: %d chunks indexed.", len(docs))


# Standard Python idiom: only run main() when this script is executed directly
# (not when imported as a module by another script)
if __name__ == "__main__":
    main()
