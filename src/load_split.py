"""Demonstrate LangChain's two-stage splitting (header-aware, then recursive) on a markdown doc."""

import os
import sys

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

# Module-level constant so the input path isn't hardcoded inline anywhere below.
DOCS_PATH = os.path.join("docs", "Sample doc for RAG input", "gcal-mcp-notes.md")


def load_and_split():
    """Load DOCS_PATH and run the two-stage split.

    Returns (header_chunks, final_chunks) so callers can inspect either stage;
    other modules (e.g. index_store.py) should import this instead of
    duplicating the splitting logic.
    """
    # Stage 0: load the raw markdown file as a single LangChain Document.
    loader = TextLoader(DOCS_PATH, encoding="utf-8")
    documents = loader.load()
    raw_text = documents[0].page_content

    # Stage 1: split on markdown headers (#, ##, ###) first, so each chunk carries
    # its section context (h1/h2/h3) in metadata *before* we cut on raw character count.
    # This splitter operates on a plain string, not a Document, hence page_content is passed directly.
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    header_chunks = header_splitter.split_text(raw_text)

    # Stage 2: recursively split each header-based chunk down to an embedding-friendly
    # size, since some sections are still too large on their own. split_documents
    # preserves each chunk's existing metadata (h1/h2/h3) instead of discarding it.
    recursive_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    final_chunks = recursive_splitter.split_documents(header_chunks)

    # Tag every final chunk with its source file for traceability downstream.
    source_name = os.path.basename(DOCS_PATH)
    for chunk in final_chunks:
        chunk.metadata["source"] = source_name

    return header_chunks, final_chunks


def main():
    # Windows consoles default to cp1252, which can't print some characters
    # (e.g. arrows, em dashes) found in the source markdown; force UTF-8 for stdout.
    sys.stdout.reconfigure(encoding="utf-8")

    header_chunks, final_chunks = load_and_split()

    print(f"Stage 1 (header split) chunk count: {len(header_chunks)}")
    print(f"Stage 2 (recursive split) chunk count: {len(final_chunks)}")

    lengths = [len(chunk.page_content) for chunk in final_chunks]
    avg_len = sum(lengths) / len(lengths)
    print(f"Chunk length -> avg: {avg_len:.1f}, min: {min(lengths)}, max: {max(lengths)}")

    for i, chunk in enumerate(final_chunks[:3]):
        print(f"\n--- Chunk {i} ---")
        print(f"metadata: {chunk.metadata}")
        print(f"page_content[:200]: {chunk.page_content[:200]}")


if __name__ == "__main__":
    main()
