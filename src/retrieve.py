"""Query the existing mcp_notes PGVector store. Retrieval only — no indexing, no generation."""

import argparse
import os
import sys

from dotenv import find_dotenv, load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGVector

EMBED_MODEL = "nomic-embed-text"
COLLECTION_NAME = "mcp_notes"
DEFAULT_QUESTION = "How does stdio transport work for an MCP server?"
TOP_K = 4


class QueryPrefixedOllamaEmbeddings(OllamaEmbeddings):
    """OllamaEmbeddings that prefixes only the query side with 'search_query: '.

    nomic-embed-text is an asymmetric model: it was trained expecting corpus
    text tagged 'search_document: ' and query text tagged 'search_query: ',
    and it relies on the caller to add these — LangChain's OllamaEmbeddings
    applies no prefixes of its own (confirmed in index_store.py's diagnostic).
    index_store.py already prefixes documents with 'search_document: ' before
    embedding; embed_documents is left untouched here so this class stays a
    drop-in embeddings object without duplicating that logic.
    """

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query("search_query: " + text)


def build_connection_string() -> str:
    load_dotenv(find_dotenv())

    user = os.environ["PGUSER"]
    password = os.environ["PGPASSWORD"]
    host = os.environ["PGHOST"]
    port = os.environ["PGPORT"]
    database = os.environ["PGDATABASE"]

    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{database}"


def run_similarity_search(vector_store, question: str):
    results = vector_store.similarity_search_with_score(question, k=TOP_K)

    # Verified against langchain_postgres source (vectorstores.py): the default
    # distance_strategy is COSINE, which maps to EmbeddingStore.embedding.cosine_distance,
    # and __query_collection orders results `sqlalchemy.asc("distance")`.
    # So the score returned here is a cosine DISTANCE, not a similarity —
    # LOWER values mean more similar (0 = identical direction, larger = less similar).
    print("Score meaning: LOWER is more similar (cosine distance, per langchain_postgres source).\n")

    scores = []
    for rank, (doc, score) in enumerate(results, start=1):
        scores.append(score)
        print(f"--- Rank {rank} ---")
        print(f"score: {score}")
        print(f"metadata: {doc.metadata}")
        print(f"text[:200]: {doc.page_content[:200]}")
        print()

    spread = max(scores) - min(scores)
    print(f"Spread (max score - min score) across {len(scores)} results: {spread}")


def run_mmr_search(vector_store, question: str):
    # MMR re-ranks for diversity among the top matches rather than pure
    # closeness, so it doesn't return per-result scores the way
    # similarity_search_with_score does.
    results = vector_store.max_marginal_relevance_search(question, k=TOP_K)

    for rank, doc in enumerate(results, start=1):
        print(f"--- Rank {rank} ---")
        print(f"metadata: {doc.metadata}")
        print(f"text[:200]: {doc.page_content[:200]}")
        print()


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Query the mcp_notes PGVector store.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="Question to search for.")
    parser.add_argument(
        "--mmr",
        action="store_true",
        help="Use max_marginal_relevance_search instead of similarity_search_with_score.",
    )
    args = parser.parse_args()

    embeddings = QueryPrefixedOllamaEmbeddings(model=EMBED_MODEL)
    connection = build_connection_string()

    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=connection,
        use_jsonb=True,
    )

    print(f"Question: {args.question}\n")

    if args.mmr:
        run_mmr_search(vector_store, args.question)
    else:
        run_similarity_search(vector_store, args.question)


if __name__ == "__main__":
    main()
