"""RAG generation over the mcp_notes PGVector store: retrieve, then answer with ChatOllama."""

import argparse
import sys
import time

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama
from langchain_postgres import PGVector

from retrieve import COLLECTION_NAME, EMBED_MODEL, QueryPrefixedOllamaEmbeddings, build_connection_string

CHAT_MODEL = "llama3.2:3b"
TOP_K = 4
DEFAULT_QUESTION = "How does stdio transport work for an MCP server?"
# Below this cosine-distance value (lower = more similar, per retrieve.py's
# verified source-level check of langchain_postgres) the best match is
# considered too weak to answer from — see run_similarity_search there.
RELEVANCE_THRESHOLD = 0.25

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using ONLY the information in the provided context. "
            "If the context does not contain the answer, say you don't know — do not "
            "use outside knowledge or guess.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_chains(vector_store, llm):
    """Assemble the LCEL pieces.

    rag_chain is the single-shot composition asked for: a parallel dict
    (context via the retriever+formatter, question via passthrough) piped
    into the prompt, the chat model, then the string parser. It's kept here
    to show that composition, but main() below invokes retrieval and
    generation as two separate steps (reusing the same prompt/llm/parser)
    so it can report retrieval and generation time separately and, in
    --gate mode, generate from already-fetched documents without a second
    embed_query call.
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    rag_chain = (
        RunnableParallel(context=retriever | format_docs, question=RunnablePassthrough())
        | PROMPT
        | llm
        | StrOutputParser()
    )
    generation_chain = PROMPT | llm | StrOutputParser()
    return rag_chain, generation_chain


def print_scores(docs_and_scores):
    print("Score meaning: LOWER is more similar (cosine distance).")
    for rank, (doc, score) in enumerate(docs_and_scores, start=1):
        print(f"  rank {rank}: score={score:.4f}  source={doc.metadata.get('source')}  h3={doc.metadata.get('h3')}")
    print()


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="RAG-answer a question from the mcp_notes store.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="Question to answer.")
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Skip generation if the best retrieved match is farther than RELEVANCE_THRESHOLD.",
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
    llm = ChatOllama(model=CHAT_MODEL)
    _, generation_chain = build_chains(vector_store, llm)

    print(f"Question: {args.question}\n")

    # Retrieval: always go through similarity_search_with_score (not the
    # plain retriever) so scores are available to print and, in --gate
    # mode, to check against RELEVANCE_THRESHOLD — one embed_query call
    # covers both needs.
    retrieval_start = time.perf_counter()
    docs_and_scores = vector_store.similarity_search_with_score(args.question, k=TOP_K)
    retrieval_time = time.perf_counter() - retrieval_start
    print(f"Retrieval time: {retrieval_time:.2f}s")
    print_scores(docs_and_scores)

    if args.gate:
        # Filter, don't just gate on the best score: this corpus's noise floor
        # sits around 0.29, so even a "passing" top result still arrives
        # alongside 3 other chunks that are mostly irrelevant. Handing a small
        # model (llama3.2:3b) that much off-topic filler tends to make it
        # conclude the answer isn't present at all, even when the one good
        # chunk is right there. Dropping the irrelevant chunks before
        # building the context fixes that without lowering k.
        kept = [(doc, score) for doc, score in docs_and_scores if score <= RELEVANCE_THRESHOLD]
        if not kept:
            best_score = min(score for _, score in docs_and_scores)
            print(f"No relevant information found. (best score: {best_score:.4f})")
            return
        print(f"Kept {len(kept)} of {len(docs_and_scores)} retrieved chunks (score <= {RELEVANCE_THRESHOLD}).\n")
        docs = [doc for doc, _ in kept]
    else:
        docs = [doc for doc, _ in docs_and_scores]

    context = format_docs(docs)

    generation_start = time.perf_counter()
    answer = generation_chain.invoke({"context": context, "question": args.question})
    generation_time = time.perf_counter() - generation_start
    print(f"Generation time: {generation_time:.2f}s\n")

    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
