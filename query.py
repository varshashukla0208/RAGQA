"""Online RAG query pipeline and CLI interface."""

from __future__ import annotations

import argparse
from typing import Any

from config import Settings, get_settings
from rag_core import (
    build_query_engine,
    collection_exists,
    create_embedding_model,
    create_llm,
    create_qdrant_client,
    create_vector_store,
    format_source_nodes,
    get_logger,
    load_index,
)

logger = get_logger(__name__)


def get_query_engine(
    settings: Settings | None = None,
    similarity_top_k: int | None = None,
) -> Any:
    """Initialize embeddings, LLM, Qdrant store, and return a configured query engine."""
    cfg = settings or get_settings()
    top_k = similarity_top_k or cfg.similarity_top_k

    client = create_qdrant_client(cfg.qdrant_host, cfg.qdrant_port)
    if not collection_exists(client, cfg.qdrant_collection_name):
        raise RuntimeError(
            f"Qdrant collection '{cfg.qdrant_collection_name}' does not exist. "
            "Run ingestion first (e.g., `python ingest.py --file sample_docs/rag_architecture_guide.pdf`)."
        )

    embed_model = create_embedding_model(cfg.embedding_model_name)
    llm = create_llm(
        model_name=cfg.ollama_model_name,
        base_url=cfg.ollama_base_url,
        request_timeout=cfg.request_timeout,
    )
    vector_store = create_vector_store(client, cfg.qdrant_collection_name)
    index = load_index(vector_store=vector_store, embed_model=embed_model)
    return build_query_engine(index=index, llm=llm, similarity_top_k=top_k)


def ask_question(query_engine: Any, question: str) -> Any:
    """Validate input and run a RAG query."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")
    logger.info("Running query (%d chars)", len(cleaned))
    return query_engine.query(cleaned)


def print_response(response: Any) -> None:
    """Print formatted answer and retrieved source citations."""
    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(response.response)

    print("\n" + "=" * 60)
    print("RETRIEVED SOURCES")
    print("=" * 60)
    for src in format_source_nodes(getattr(response, "source_nodes", [])):
        print(
            f"\n[{src['rank']}] {src['file_name']} (Page {src['page_label']}) "
            f"| Score: {src['score']:.4f}"
        )
        print("-" * 40)
        print(src["text"][:500])


def main() -> None:
    """CLI entry point for single-shot or interactive RAG Q&A."""
    parser = argparse.ArgumentParser(description="Query indexed PDFs via Ollama + Qdrant.")
    parser.add_argument("--question", "-q", type=str, help="Ask a single question and exit.")
    parser.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    query_engine = get_query_engine(similarity_top_k=args.top_k)

    if args.question:
        response = ask_question(query_engine, args.question)
        print_response(response)
        return

    while True:
        question = input("\nAsk a question (q to quit): ")
        if question.strip().lower() == "q":
            break
        try:
            response = ask_question(query_engine, question)
            print_response(response)
        except ValueError as exc:
            print(f"Input error: {exc}")


if __name__ == "__main__":
    main()
