"""Embed the split markdown chunks with Ollama and upsert them into a PGVector store.

Idempotency choice: stable, deterministic IDs (not pre_delete_collection).
langchain_postgres.PGVector.add_embeddings() inserts with an
`ON CONFLICT (id) DO UPDATE` — so re-running this script with the same chunk
IDs *updates* existing rows in place instead of inserting duplicates.
Deleting the collection on every run was rejected: it would also nuke rows
belonging to other tables/experiments sharing the same collection name, and
it forces a full re-embed even when nothing changed. Stable IDs give the
same "safe to re-run" guarantee at lower cost.
"""

import os
import sys
import time
import uuid

from dotenv import find_dotenv, load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGVector

from load_split import load_and_split

EMBED_MODEL = "nomic-embed-text"
COLLECTION_NAME = "mcp_notes"
# nomic-embed-text's documented convention: corpus text embedded for storage
# gets this prefix. The diagnostic above shows OllamaEmbeddings won't add it
# for us, so we add it ourselves only for the text handed to embed_documents()
# — the stored page_content stays unprefixed (see add_embeddings() call below).
DOCUMENT_PREFIX = "search_document: "
# Fixed namespace so uuid5(...) below is deterministic across runs/machines.
ID_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


def run_prefix_diagnostic(embeddings):
    """Check whether langchain_ollama silently applies nomic's 'search_document:'
    prefix, or passes text straight through unmodified.

    If the wrapper normalizes an already-prefixed string down to the same
    text it would have prefixed itself, both embeddings collapse to the same
    underlying model input and come out identical. If it does no prefixing
    at all (a raw passthrough), the two calls send two different literal
    strings to Ollama and the vectors will differ.
    """
    print("=== Diagnostic: does OllamaEmbeddings auto-apply nomic prefixes? ===")
    texts = ["hello world", "search_document: hello world"]
    # embed_documents is the document-embedding method (embed_query is the
    # separate query-side method); using it here is what the diagnostic asks for.
    vectors = embeddings.embed_documents(texts)
    vec_plain, vec_prefixed = vectors

    identical = vec_plain == vec_prefixed
    print(f"Vectors identical: {identical}")
    print(f"Vector dimension: {len(vec_plain)}")

    if identical:
        print(
            "Verdict: OllamaEmbeddings normalizes a pre-existing 'search_document: ' "
            "prefix, so both inputs resolve to the same text sent to the model."
        )
    else:
        print(
            "Verdict: OllamaEmbeddings does NOT auto-apply nomic prefixes — it passes "
            "text straight through. 'search_document: ' / 'search_query: ' must be "
            "added manually to get nomic-embed-text's intended asymmetric retrieval behavior."
        )
    print()


def build_connection_string() -> str:
    # find_dotenv() walks up from this file's directory, so it locates the
    # repo-root .env regardless of the shell's current working directory.
    load_dotenv(find_dotenv())

    user = os.environ["PGUSER"]
    password = os.environ["PGPASSWORD"]
    host = os.environ["PGHOST"]
    port = os.environ["PGPORT"]
    database = os.environ["PGDATABASE"]

    # langchain_postgres's PGVector requires the psycopg (v3) driver prefix,
    # not the bare "postgresql://" URL psycopg2-based tools use.
    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{database}"


def stable_chunk_id(source: str, index: int) -> str:
    # Deterministic per (source file, chunk position): the same document
    # split the same way always yields the same ID for "the 5th chunk of
    # gcal-mcp-notes.md", so add_documents() upserts instead of duplicating.
    return str(uuid.uuid5(ID_NAMESPACE, f"{source}#{index}"))


def main():
    # Windows consoles default to cp1252; force UTF-8 so the em dashes/arrows
    # in the source markdown's metadata don't crash printing.
    sys.stdout.reconfigure(encoding="utf-8")

    # One embeddings object, reused for the diagnostic and the real indexing
    # below — no reason to stand up two Ollama clients.
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Diagnostic runs first, before any DB/file work, as requested.
    run_prefix_diagnostic(embeddings)

    # Reuse the two-stage splitter from load_split.py rather than duplicating it.
    _, chunks = load_and_split()

    connection = build_connection_string()

    # use_jsonb=True stores chunk metadata (h1/h2/h3/source) as native JSONB
    # instead of PGVector's legacy key-value metadata table, so it's queryable
    # with normal Postgres JSON operators.
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=connection,
        use_jsonb=True,
    )

    ids = [stable_chunk_id(chunk.metadata.get("source", "unknown"), i) for i, chunk in enumerate(chunks)]
    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]

    # add_documents()/add_texts() would embed and store the exact same string,
    # so we can't use them here without prefixing the stored page_content too.
    # Instead: embed the prefixed text ourselves, then call add_embeddings()
    # directly, which takes texts (what gets stored) and embeddings (what gets
    # indexed) as separate arguments — same upsert-on-id behavior as
    # add_documents(), just with the two decoupled.
    # NOTE: this prefix is the storage/document side only. At query time,
    # the query string must be embedded with the "search_query: " prefix
    # instead — nomic-embed-text is asymmetric, so query and document sides
    # use different prefixes.
    prefixed_texts = [DOCUMENT_PREFIX + text for text in texts]

    start = time.perf_counter()
    vectors = embeddings.embed_documents(prefixed_texts)
    added_ids = vector_store.add_embeddings(texts=texts, embeddings=vectors, metadatas=metadatas, ids=ids)
    elapsed = time.perf_counter() - start

    print(f"add_documents elapsed: {elapsed:.2f}s")
    print(f"Documents added: {len(added_ids)}")


if __name__ == "__main__":
    main()
