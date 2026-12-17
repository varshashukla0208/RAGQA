"""Streamlit web application for local PDF RAG Question Answering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from config import Settings, get_settings
from ingest import ingest_files
from query import ask_question, get_query_engine
from rag_core import create_qdrant_client, format_source_nodes, get_collection_stats

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide",
)

settings: Settings = get_settings()

if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_resource
def load_cached_query_engine(top_k: int) -> Any:
    """Cache the query engine per top_k value across Streamlit reruns."""
    return get_query_engine(settings=settings, similarity_top_k=top_k)


def get_system_status() -> dict[str, Any]:
    """Safely check Qdrant availability and indexed chunk count."""
    try:
        client = create_qdrant_client(settings.qdrant_host, settings.qdrant_port)
        stats = get_collection_stats(client, settings.qdrant_collection_name)
        return {"connected": True, **stats, "error": None}
    except Exception as exc:  # noqa: BLE001 - surface connection error gracefully in UI
        return {"connected": False, "exists": False, "points_count": 0, "error": str(exc)}


def run_ingestion_and_refresh(pdf_paths: list[Path]) -> None:
    """Ingest PDF files and clear cached query engines so updates take effect immediately."""
    summary = ingest_files(pdf_paths, settings=settings)
    load_cached_query_engine.clear()
    if summary["ingested_files"]:
        st.sidebar.success(
            f"Indexed {', '.join(summary['ingested_files'])} "
            f"({summary['chunks_created']} chunks)."
        )
    if summary["skipped_files"]:
        st.sidebar.info(f"Already indexed (skipped): {', '.join(summary['skipped_files'])}")


st.title("📚 Local PDF RAG Chatbot")
st.caption(
    f"Embeddings: `{settings.embedding_model_name}` | "
    f"Vector DB: `Qdrant` | LLM: `{settings.ollama_model_name}`"
)

# -------------------------------------
# SIDEBAR: STATUS, SAMPLE DEMO & UPLOAD
# -------------------------------------
st.sidebar.header("System Status")
status = get_system_status()
if status["connected"]:
    st.sidebar.success(
        f"Qdrant connected | Chunks indexed: **{status['points_count']}**"
    )
else:
    st.sidebar.error("Qdrant offline. Run `docker compose up -d` to start Qdrant.")

st.sidebar.divider()
st.sidebar.header("1-Click Demo")
if settings.sample_pdf_path.exists():
    if st.sidebar.button("Load & Index Sample Guide", use_container_width=True):
        if not status["connected"]:
            st.sidebar.error("Start Qdrant before indexing.")
        else:
            with st.sidebar:
                with st.spinner("Indexing sample guide..."):
                    run_ingestion_and_refresh([settings.sample_pdf_path])
            st.rerun()
else:
    st.sidebar.warning("Sample guide not found at configured path.")

st.sidebar.divider()
st.sidebar.header("Upload Your PDF")
uploaded_file = st.sidebar.file_uploader("Choose a PDF", type=["pdf"])

if uploaded_file is not None:
    safe_name = Path(uploaded_file.name).name
    settings.pdf_directory.mkdir(parents=True, exist_ok=True)
    save_path = settings.pdf_directory / safe_name

    if st.sidebar.button("Process Uploaded PDF", use_container_width=True):
        if not status["connected"]:
            st.sidebar.error("Start Qdrant before indexing.")
        else:
            save_path.write_bytes(uploaded_file.getbuffer())
            with st.sidebar:
                with st.spinner(f"Indexing {safe_name}..."):
                    run_ingestion_and_refresh([save_path])
            st.rerun()

st.sidebar.divider()
st.sidebar.header("Retrieval Settings")
top_k = st.sidebar.slider(
    "Top-K Retrieved Chunks",
    min_value=1,
    max_value=10,
    value=settings.similarity_top_k,
)

if st.sidebar.button("Clear Chat History", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

# -------------------------------------
# MAIN CHAT INTERFACE
# -------------------------------------
if not status["connected"]:
    st.warning(
        "Qdrant is not reachable. Start it with `docker compose up -d` and refresh this page."
    )
elif not status["exists"] or status["points_count"] == 0:
    st.info(
        "No documents indexed yet. Click **Load & Index Sample Guide** or upload a PDF in the "
        "sidebar to begin."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved Sources"):
                for src in message["sources"]:
                    st.markdown(
                        f"**[{src['rank']}] {src['file_name']}** "
                        f"(Page {src['page_label']} | Score: `{src['score']:.4f}`)"
                    )
                    st.caption(src["text"])

prompt = st.chat_input("Ask a question about your indexed PDFs...")
if prompt is not None:
    if not prompt.strip():
        st.warning("Please enter a non-empty question.")
    elif not status["connected"] or not status["exists"] or status["points_count"] == 0:
        st.error("Please start Qdrant and index at least one PDF before asking questions.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating grounded answer..."):
                try:
                    engine = load_cached_query_engine(top_k)
                    response = ask_question(engine, prompt)
                    answer_text = str(response.response)
                    sources = format_source_nodes(getattr(response, "source_nodes", []))
                except Exception as exc:  # noqa: BLE001 - display actionable runtime error
                    answer_text = f"Query failed: {exc}"
                    sources = []

            st.markdown(answer_text)
            if sources:
                with st.expander("Retrieved Sources"):
                    for src in sources:
                        st.markdown(
                            f"**[{src['rank']}] {src['file_name']}** "
                            f"(Page {src['page_label']} | Score: `{src['score']:.4f}`)"
                        )
                        st.caption(src["text"])

        st.session_state.messages.append(
            {"role": "assistant", "content": answer_text, "sources": sources}
        )
