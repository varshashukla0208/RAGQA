"""Shared core utilities for Qdrant, embeddings, LLM, and citation formatting."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from config import DEFAULT_QA_PROMPT_TEMPLATE


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a configured logger with consistent formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def create_embedding_model(model_name: str) -> Any:
    """Instantiate the HuggingFace embedding model."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=model_name)


def create_qdrant_client(host: str, port: int) -> Any:
    """Create a Qdrant client connected to the configured host and port."""
    from qdrant_client import QdrantClient

    return QdrantClient(host=host, port=port)


def collection_exists(client: Any, collection_name: str) -> bool:
    """Check whether a Qdrant collection exists."""
    return bool(client.collection_exists(collection_name=collection_name))


def get_collection_stats(client: Any, collection_name: str) -> dict[str, Any]:
    """Return connection and point-count statistics for a Qdrant collection."""
    if not collection_exists(client, collection_name):
        return {"exists": False, "points_count": 0}
    info = client.get_collection(collection_name=collection_name)
    return {
        "exists": True,
        "points_count": getattr(info, "points_count", 0) or 0,
    }


def get_indexed_file_hashes(client: Any, collection_name: str) -> set[str]:
    """Fetch SHA-256 file hashes already stored in Qdrant payloads."""
    if not collection_exists(client, collection_name):
        return set()

    hashes: set[str] = set()
    next_offset: Any = None
    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=next_offset,
            with_payload=["file_hash"],
            with_vectors=False,
        )
        for record in records:
            payload = getattr(record, "payload", None) or {}
            file_hash = payload.get("file_hash")
            if isinstance(file_hash, str) and file_hash:
                hashes.add(file_hash)
        if next_offset is None:
            break
    return hashes


def create_vector_store(client: Any, collection_name: str) -> Any:
    """Create a LlamaIndex QdrantVectorStore wrapper."""
    from llama_index.vector_stores.qdrant import QdrantVectorStore

    return QdrantVectorStore(client=client, collection_name=collection_name)


def create_llm(
    model_name: str,
    base_url: str,
    request_timeout: float,
    temperature: float = 0.1,
) -> Any:
    """Instantiate the Ollama LLM client."""
    from llama_index.llms.ollama import Ollama

    return Ollama(
        model=model_name,
        base_url=base_url,
        temperature=temperature,
        request_timeout=request_timeout,
    )


def load_index(vector_store: Any, embed_model: Any) -> Any:
    """Load an existing VectorStoreIndex backed by Qdrant."""
    from llama_index.core import VectorStoreIndex

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )


def build_query_engine(
    index: Any,
    llm: Any,
    similarity_top_k: int,
    prompt_template: str | None = None,
) -> Any:
    """Build a LlamaIndex query engine with a grounded QA prompt."""
    from llama_index.core import PromptTemplate

    qa_template = PromptTemplate(prompt_template or DEFAULT_QA_PROMPT_TEMPLATE)
    return index.as_query_engine(
        llm=llm,
        similarity_top_k=similarity_top_k,
        text_qa_template=qa_template,
    )


def format_source_nodes(source_nodes: list[Any]) -> list[dict[str, Any]]:
    """Normalize retrieved LlamaIndex source nodes into citation dicts."""
    formatted: list[dict[str, Any]] = []
    for idx, node_with_score in enumerate(source_nodes, start=1):
        node = getattr(node_with_score, "node", node_with_score)
        metadata = getattr(node, "metadata", None) or {}
        text = getattr(node_with_score, "text", None)
        if text is None and hasattr(node, "get_content"):
            text = node.get_content()

        score = getattr(node_with_score, "score", None)
        formatted.append(
            {
                "rank": idx,
                "file_name": metadata.get("file_name", "Unknown source"),
                "page_label": metadata.get("page_label", "N/A"),
                "score": float(score) if score is not None else 0.0,
                "text": text or "",
            }
        )
    return formatted
