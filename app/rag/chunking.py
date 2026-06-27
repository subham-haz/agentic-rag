"""
Document Loading and Chunking
==============================

This module handles the first stage of the RAG pipeline: taking raw documents
and splitting them into smaller, overlapping chunks suitable for retrieval.

Why chunk documents?
    - LLMs have limited context windows, so we can't feed entire documents
    - Smaller chunks allow more precise retrieval (find the exact relevant paragraph)
    - Overlap between chunks ensures we don't lose information at chunk boundaries

How chunking works:
    1. The RecursiveCharacterTextSplitter tries to split at natural boundaries:
       First by double newlines (paragraphs), then single newlines, then sentences,
       then words, and finally characters as a last resort.
    2. Each chunk is ~800 characters (configurable) with ~120 character overlap.
    3. Each chunk gets a unique UUID and metadata tracking its source file and position.

Example:
    A 5000-character document might be split into 7 chunks of ~800 chars each,
    with ~120 chars overlapping between consecutive chunks.

Usage:
    from app.rag.chunking import load_directory
    docs = load_directory("data/")  # Returns list of Document chunks
"""

from __future__ import annotations

import uuid
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.core.schemas import Document


def _splitter() -> RecursiveCharacterTextSplitter:
    """
    Create a text splitter configured with settings from the .env file.

    The RecursiveCharacterTextSplitter is the recommended splitter for most use cases.
    It tries to keep semantically related text together by splitting at natural
    boundaries in this priority order:
        1. "\\n\\n" (paragraph breaks)    -- best: keeps paragraphs intact
        2. "\\n"   (line breaks)          -- good: keeps lines together
        3. ". "    (sentence boundaries)  -- okay: keeps sentences whole
        4. " "     (word boundaries)      -- fallback: splits between words
        5. ""      (character level)      -- last resort: splits mid-word

    Returns:
        RecursiveCharacterTextSplitter: A configured text splitter instance.
    """
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,       # Max characters per chunk (default: 800)
        chunk_overlap=settings.chunk_overlap,  # Overlap between chunks (default: 120)
        separators=["\n\n", "\n", ". ", " ", ""],  # Priority order for split points
    )


def chunk_text(text: str, source: str) -> list[Document]:
    """
    Split a single text string into multiple Document chunks.

    Each chunk gets:
        - A unique UUID as its identifier
        - The source filename in its metadata (for citation tracking)
        - Its position index in the metadata (for ordering/debugging)

    Args:
        text:   The full text content to split into chunks.
        source: The source filename (e.g., "architecture.md") for metadata tracking.

    Returns:
        list[Document]: A list of Document objects, each containing one chunk.
    """
    # Split the text into a list of strings, each ≤ chunk_size characters
    chunks = _splitter().split_text(text)

    # Wrap each chunk string into a Document object with metadata
    return [
        Document(
            id=str(uuid.uuid4()),  # Generate a unique ID for each chunk
            content=chunk,
            metadata={"source": source, "chunk_index": i},  # Track origin and position
        )
        for i, chunk in enumerate(chunks)
    ]


def load_directory(path: str | Path) -> list[Document]:
    """
    Load all .txt and .md files from a directory, chunk them, and return Document objects.

    This is the main entry point for document ingestion. It:
        1. Recursively scans the directory for .txt and .md files
        2. Reads each file's content
        3. Splits each file into chunks using chunk_text()
        4. Returns all chunks from all files as a flat list

    Args:
        path: Path to the directory containing documents to ingest.
              Can be a string or a Path object.

    Returns:
        list[Document]: All chunks from all files in the directory.
                        Empty list if no matching files are found.
    """
    base = Path(path)
    docs: list[Document] = []

    # sorted() ensures consistent ordering across runs (reproducibility)
    for file in sorted(base.glob("**/*")):
        # Only process text and markdown files
        if file.suffix.lower() in {".txt", ".md"}:
            text = file.read_text(encoding="utf-8")
            docs.extend(chunk_text(text, source=str(file.name)))

    return docs
