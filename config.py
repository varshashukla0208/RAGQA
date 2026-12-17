"""Global configuration for the PDF RAG system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_QA_PROMPT_TEMPLATE = (
    "You are a precise technical assistant answering questions strictly from the "
    "provided context.\n"
    "Follow these rules:\n"
    "1. Answer ONLY using facts supported by the context below.\n"
    "2. If the context does not contain enough information, state clearly: "
    "'I do not have enough information in the indexed documents to answer this.'\n"
    "3. Reference specific concepts or source details when relevant.\n\n"
    "Context:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Answer: "
)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    pdf_directory: Path
    sample_pdf_path: Path
    qdrant_host: str
    qdrant_port: int
    qdrant_collection_name: str
    chunk_size: int
    chunk_overlap: int
    embedding_model_name: str
    ollama_model_name: str
    ollama_base_url: str
    similarity_top_k: int
    request_timeout: float
    log_level: str

    @classmethod
    def from_env(cls) -> Settings:
        """Build a Settings instance from environment variables."""
        pdf_dir = Path(os.getenv("PDF_DIRECTORY", str(BASE_DIR / "pdfs")))
        if not pdf_dir.is_absolute():
            pdf_dir = (BASE_DIR / pdf_dir).resolve()

        sample_pdf = Path(
            os.getenv(
                "SAMPLE_PDF_PATH",
                str(BASE_DIR / "sample_docs" / "rag_architecture_guide.pdf"),
            )
        )
        if not sample_pdf.is_absolute():
            sample_pdf = (BASE_DIR / sample_pdf).resolve()

        return cls(
            pdf_directory=pdf_dir,
            sample_pdf_path=sample_pdf,
            qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
            qdrant_collection_name=os.getenv("QDRANT_COLLECTION_NAME", "pdf_documents"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "512")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
            embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5"),
            ollama_model_name=os.getenv("OLLAMA_MODEL_NAME", "llama3:8b"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            similarity_top_k=int(os.getenv("SIMILARITY_TOP_K", "5")),
            request_timeout=float(os.getenv("REQUEST_TIMEOUT", "600.0")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )


def get_settings() -> Settings:
    """Return current environment-backed settings."""
    return Settings.from_env()


_DEFAULT_SETTINGS = get_settings()

PDF_DIRECTORY = str(_DEFAULT_SETTINGS.pdf_directory)
SAMPLE_PDF_PATH = str(_DEFAULT_SETTINGS.sample_pdf_path)
QDRANT_COLLECTION_NAME = _DEFAULT_SETTINGS.qdrant_collection_name
CHUNK_SIZE = _DEFAULT_SETTINGS.chunk_size
CHUNK_OVERLAP = _DEFAULT_SETTINGS.chunk_overlap
EMBEDDING_MODEL_NAME = _DEFAULT_SETTINGS.embedding_model_name
QDRANT_HOST = _DEFAULT_SETTINGS.qdrant_host
QDRANT_PORT = _DEFAULT_SETTINGS.qdrant_port
SIMILARITY_TOP_K = _DEFAULT_SETTINGS.similarity_top_k
OLLAMA_MODEL_NAME = _DEFAULT_SETTINGS.ollama_model_name
OLLAMA_BASE_URL = _DEFAULT_SETTINGS.ollama_base_url
REQUEST_TIMEOUT = _DEFAULT_SETTINGS.request_timeout
LOG_LEVEL = _DEFAULT_SETTINGS.log_level
