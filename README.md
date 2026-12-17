# Local PDF RAG Chatbot (`RAGQA`)

[![CI](https://github.com/varshashukla0208/RAGQA/actions/workflows/ci.yml/badge.svg)](https://github.com/varshashukla0208/RAGQA/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-structured, privacy-preserving **Retrieval-Augmented Generation (RAG)** system for PDF Question Answering—running 100% locally with **LlamaIndex**, **Qdrant**, **HuggingFace Embeddings (`BAAI/bge-small-en-v1.5`)**, **Ollama (`llama3:8b`)**, and **Streamlit**, complete with **SHA-256 deduplicated ingestion**, **grounded source citations**, and an **automated retrieval + RAGAS evaluation suite**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Offline / Upload Ingestion"]
        A["PDF Documents"] --> B["SimpleDirectoryReader<br/>(PyMuPDF + Page Metadata)"]
        B --> C["SHA-256 Deduplication<br/>(Skip Already-Indexed Files)"]
        C --> D["SentenceSplitter<br/>(512 tokens, 50 overlap)"]
        D --> E["BAAI/bge-small-en-v1.5<br/>(384-dim Embeddings)"]
        E --> F[("Qdrant Vector DB<br/>(Docker Volume)")]
    end

    subgraph Query["Online Query & Grounded Generation"]
        Q["User Question"] --> QE["Query Embedding<br/>(BGE-small)"]
        QE --> F
        F -->|"Top-K Chunks"| P["Grounded QA Prompt<br/>(Strict Context + Refusal Rule)"]
        P --> LLM["Ollama (llama3:8b)"]
        LLM --> R["Answer + Page Citations<br/>(Streamlit Chat UI / CLI)"]
    end
```

---

## Key Engineering Features

- **Idempotent SHA-256 Ingestion:** Every PDF is hashed before embedding and tracked via Qdrant payload metadata (`file_hash`), preventing duplicate vectors across repeated uploads or CLI runs.
- **Grounded Anti-Hallucination Prompting:** Enforces strict context-only answering and explicit refusal when retrieved passages lack sufficient evidence.
- **Page-Level Citations & Multi-Turn Chat UI:** Streamlit chat interface (`st.chat_message`) displays source filename, page label, cosine similarity score, and exact supporting snippet for every answer.
- **1-Click Sample Demo:** Includes a self-contained sample technical PDF (`sample_docs/rag_architecture_guide.pdf`) so reviewers can test ingestion and Q&A immediately without hunting for documents.
- **Retrieval & RAGAS Evaluation Harness:** Built-in `eval/evaluate.py` benchmarks **Hit Rate@K**, **MRR@K**, **Average Latency**, and optional **RAGAS** metrics (`Faithfulness`, `Answer Relevancy`, `Context Precision`).
- **Environment-Driven & Tested:** Clean `.env` configuration (`config.py`), Dockerized Qdrant (`docker-compose.yml`), `unittest`/`pytest` test suite with mocked infrastructure, and GitHub Actions CI (`ruff` + `pytest`).

---

## Tech Stack & Design Decisions

| Layer | Choice | Why |
| :--- | :--- | :--- |
| **Orchestration** | LlamaIndex (`0.12.x`) | Clean abstractions for `SentenceSplitter`, vector store adapters, and prompt templates |
| **Vector Store** | Qdrant (`docker-compose`) | Fast HNSW indexing, payload metadata filtering for SHA-256 deduplication, persistent storage |
| **Embeddings** | `BAAI/bge-small-en-v1.5` | Strong MTEB retrieval accuracy in 384 dims; fast on local CPU/GPU |
| **LLM Inference** | Ollama (`llama3:8b`) | Zero external API keys or data leakage; easy model swapping via `.env` |
| **Evaluation** | Custom Retrieval + RAGAS | Separates retrieval failures (Hit Rate / MRR) from generation faithfulness |

---

## Quickstart

### 1. Prerequisites
- Python **3.12+**
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for Qdrant)
- [Ollama](https://ollama.com/) installed locally with a model pulled:
  ```bash
  ollama pull llama3:8b
  ```

### 2. Clone & Install
```bash
git clone https://github.com/varshashukla0208/RAGQA.git
cd RAGQA

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 3. Start Qdrant Vector Database
```bash
docker compose up -d
```
Verify Qdrant is healthy at `http://localhost:6333/dashboard`.

### 4. Run the 1-Click Streamlit App
```bash
streamlit run app.py
```
1. In the sidebar, click **Load & Index Sample Guide** (or upload your own PDF).
2. Ask a question in the chat box, such as:
   - *"What chunk size and overlap are used during ingestion?"*
   - *"How does the pipeline prevent duplicate vectors in Qdrant?"*

### 5. CLI Usage (Optional)
```bash
# Ingest a specific PDF (or omit --file to ingest all PDFs in ./pdfs)
python ingest.py --file sample_docs/rag_architecture_guide.pdf

# Ask a single question from the terminal
python query.py --question "Which embedding model is used?"

# Or launch interactive CLI chat
python query.py
```

---

## Evaluation & Benchmarking

Evaluate retrieval quality (**Hit Rate@K**, **MRR@K**, **Latency**) against the included ground-truth benchmark (`eval/sample_questions.json`) after indexing `sample_docs/rag_architecture_guide.pdf`:

```bash
# Retrieval + Latency benchmark (runs fully locally via Ollama + Qdrant)
python -m eval.evaluate

# Full benchmark including RAGAS LLM-as-judge metrics
python -m eval.evaluate --ragas
```

Reports are exported to `eval/results/latest_report.json`.

---

## Configuration

Copy `.env.example` to `.env` to override defaults:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PDF_DIRECTORY` | `./pdfs` | Directory for uploaded/local PDFs |
| `SAMPLE_PDF_PATH` | `./sample_docs/rag_architecture_guide.pdf` | Built-in demo PDF path |
| `QDRANT_HOST` | `localhost` | Qdrant hostname |
| `QDRANT_PORT` | `6333` | Qdrant HTTP port |
| `QDRANT_COLLECTION_NAME` | `pdf_documents` | Target Qdrant collection |
| `CHUNK_SIZE` | `512` | Token chunk size for `SentenceSplitter` |
| `CHUNK_OVERLAP` | `50` | Overlapping tokens between chunks |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | HuggingFace embedding model |
| `OLLAMA_MODEL_NAME` | `llama3:8b` | Local Ollama model tag |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `SIMILARITY_TOP_K` | `5` | Number of chunks retrieved per query |

---

## Running Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -v
```

---

## Project Structure

```text
RAGQA/
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff + pytest)
├── eval/
│   ├── evaluate.py                 # Hit Rate@K, MRR@K & RAGAS benchmark runner
│   └── sample_questions.json       # Ground-truth QA benchmark set
├── pdfs/                           # User PDFs (gitignored except .gitkeep)
├── sample_docs/
│   └── rag_architecture_guide.pdf  # Original sample PDF for 1-click demo
├── tests/
│   └── test_rag.py                 # Unit tests for config, dedup, query & eval
├── app.py                          # Streamlit multi-turn RAG chat interface
├── config.py                       # Environment-backed Settings dataclass
├── ingest.py                       # Idempotent PDF ingestion CLI & helpers
├── query.py                        # Query engine builder & CLI interface
├── rag_core.py                     # Shared Qdrant, embedding, LLM & citation utils
├── docker-compose.yml              # One-command Qdrant service
├── pyproject.toml                  # Ruff & Pytest configuration
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Test & lint dependencies
├── .env.example                    # Environment configuration template
└── LICENSE                         # MIT License
```

---

## Roadmap

- [ ] Hybrid retrieval combining dense vectors with BM25 sparse search
- [ ] Cross-encoder reranking (`BAAI/bge-reranker-base`) before LLM context injection
- [ ] Streaming token responses in Streamlit chat UI
- [ ] FastAPI REST backend decoupling ingestion/query from the frontend
