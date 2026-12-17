"""Offline and programmatic PDF ingestion pipeline with SHA-256 deduplication."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from config import Settings, get_settings
from rag_core import (
    compute_file_sha256,
    create_embedding_model,
    create_qdrant_client,
    create_vector_store,
    get_indexed_file_hashes,
    get_logger,
)

logger = get_logger(__name__)


def load_documents(
    input_files: list[Path] | None = None,
    input_dir: Path | None = None,
) -> list[Any]:
    """Load PDF documents from explicit file paths or a directory."""
    from llama_index.core import SimpleDirectoryReader

    if input_files:
        reader = SimpleDirectoryReader(input_files=[str(p) for p in input_files])
    elif input_dir is not None:
        if not input_dir.exists():
            raise FileNotFoundError(f"PDF directory does not exist: {input_dir}")
        reader = SimpleDirectoryReader(input_dir=str(input_dir), required_exts=[".pdf"])
    else:
        raise ValueError("Provide either input_files or input_dir.")

    documents = reader.load_data()
    logger.info("Loaded %d document page(s)", len(documents))
    return documents


def attach_file_hashes(
    documents: list[Any],
    hash_by_path: dict[str, str] | None = None,
) -> list[Any]:
    """Attach SHA-256 file_hash metadata to each document for deduplication."""
    computed_cache: dict[str, str] = dict(hash_by_path or {})
    for doc in documents:
        metadata = getattr(doc, "metadata", None)
        if metadata is None:
            continue
        file_path_str = metadata.get("file_path")
        if not file_path_str:
            continue
        resolved = str(Path(file_path_str).resolve())
        if resolved not in computed_cache and Path(resolved).exists():
            computed_cache[resolved] = compute_file_sha256(Path(resolved))
        if resolved in computed_cache:
            metadata["file_hash"] = computed_cache[resolved]
    return documents


def filter_unindexed_files(
    file_paths: list[Path],
    indexed_hashes: set[str],
) -> tuple[list[Path], list[Path], dict[str, str]]:
    """Split candidate PDF paths into unindexed files and already-indexed duplicates."""
    to_ingest: list[Path] = []
    skipped: list[Path] = []
    hash_by_path: dict[str, str] = {}
    seen_batch_hashes: set[str] = set()

    for path in file_paths:
        resolved = path.resolve()
        file_hash = compute_file_sha256(resolved)
        hash_by_path[str(resolved)] = file_hash
        if file_hash in indexed_hashes or file_hash in seen_batch_hashes:
            skipped.append(path)
        else:
            seen_batch_hashes.add(file_hash)
            to_ingest.append(path)

    return to_ingest, skipped, hash_by_path


def create_nodes(
    documents: list[Any],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Any]:
    """Split loaded documents into overlapping text nodes."""
    from llama_index.core.node_parser import SentenceSplitter

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents(documents)
    logger.info("Created %d chunk(s)", len(nodes))
    return nodes


def build_index(
    nodes: list[Any],
    embed_model: Any,
    vector_store: Any,
) -> Any:
    """Generate embeddings for nodes and store them in Qdrant."""
    from llama_index.core import StorageContext, VectorStoreIndex

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(
        nodes,
        embed_model=embed_model,
        storage_context=storage_context,
    )
    logger.info("Stored %d chunk(s) in Qdrant", len(nodes))
    return index


def ingest_files(
    file_paths: list[Path],
    settings: Settings | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run end-to-end idempotent ingestion for one or more PDF files."""
    cfg = settings or get_settings()
    valid_paths = [p for p in file_paths if p.exists() and p.suffix.lower() == ".pdf"]
    if not valid_paths:
        raise FileNotFoundError("No valid PDF files found to ingest.")

    client = create_qdrant_client(cfg.qdrant_host, cfg.qdrant_port)
    indexed_hashes = set() if force else get_indexed_file_hashes(client, cfg.qdrant_collection_name)

    to_ingest, skipped, hash_by_path = filter_unindexed_files(valid_paths, indexed_hashes)
    if not to_ingest:
        logger.info("All %d PDF(s) already indexed; skipping.", len(skipped))
        return {
            "ingested_files": [],
            "skipped_files": [p.name for p in skipped],
            "chunks_created": 0,
        }

    documents = load_documents(input_files=to_ingest)
    attach_file_hashes(documents, hash_by_path=hash_by_path)
    nodes = create_nodes(documents, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)

    embed_model = create_embedding_model(cfg.embedding_model_name)
    vector_store = create_vector_store(client, cfg.qdrant_collection_name)
    build_index(nodes=nodes, embed_model=embed_model, vector_store=vector_store)

    return {
        "ingested_files": [p.name for p in to_ingest],
        "skipped_files": [p.name for p in skipped],
        "chunks_created": len(nodes),
    }


def ingest_directory(
    directory: Path | None = None,
    settings: Settings | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest all PDFs found in the target directory."""
    cfg = settings or get_settings()
    target_dir = directory or cfg.pdf_directory
    target_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(target_dir.glob("*.pdf"))
    return ingest_files(pdf_files, settings=cfg, force=force)


def main() -> None:
    """CLI entry point for PDF ingestion."""
    parser = argparse.ArgumentParser(description="Ingest PDF files into Qdrant.")
    parser.add_argument("--file", type=Path, help="Path to a single PDF file to ingest.")
    parser.add_argument("--dir", type=Path, help="Directory of PDF files to ingest.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest files even if their SHA-256 hash already exists in Qdrant.",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.file:
        summary = ingest_files([args.file], settings=settings, force=args.force)
    else:
        summary = ingest_directory(directory=args.dir, settings=settings, force=args.force)

    print(
        f"Ingestion summary -> ingested: {summary['ingested_files']}, "
        f"skipped: {summary['skipped_files']}, chunks: {summary['chunks_created']}"
    )


if __name__ == "__main__":
    main()
