"""Automated evaluation suite for retrieval quality (Hit Rate@K, MRR@K) and optional RAGAS."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from config import BASE_DIR, get_settings
from query import ask_question, get_query_engine
from rag_core import format_source_nodes, get_logger

logger = get_logger(__name__)

DEFAULT_DATASET_PATH = BASE_DIR / "eval" / "sample_questions.json"
DEFAULT_OUTPUT_PATH = BASE_DIR / "eval" / "results" / "latest_report.json"


def compute_retrieval_metrics(
    retrieved_texts: list[str],
    expected_keywords: list[str],
) -> dict[str, float]:
    """Compute binary hit@k and reciprocal rank for a single query's retrieved chunks."""
    if not expected_keywords:
        return {"hit": 1.0 if retrieved_texts else 0.0, "reciprocal_rank": 1.0 if retrieved_texts else 0.0}

    normalized_keywords = [kw.lower() for kw in expected_keywords]
    for rank, text in enumerate(retrieved_texts, start=1):
        lowered = text.lower()
        if any(kw in lowered for kw in normalized_keywords):
            return {"hit": 1.0, "reciprocal_rank": 1.0 / rank}
    return {"hit": 0.0, "reciprocal_rank": 0.0}


def run_ragas_evaluation(records: list[dict[str, Any]], settings: Any) -> dict[str, float]:
    """Run RAGAS Faithfulness, Answer Relevancy, and Context Precision using Ollama."""
    from datasets import Dataset
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.llms.ollama import Ollama
    from ragas import evaluate
    from ragas.embeddings import LlamaIndexEmbeddingsWrapper
    from ragas.llms import LlamaIndexLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    ragas_dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in records],
            "answer": [r["answer"] for r in records],
            "contexts": [r["contexts"] for r in records],
            "ground_truth": [r["ground_truth"] for r in records],
        }
    )

    llm = LlamaIndexLLMWrapper(
        Ollama(
            model=settings.ollama_model_name,
            base_url=settings.ollama_base_url,
            request_timeout=settings.request_timeout,
        )
    )
    embeddings = LlamaIndexEmbeddingsWrapper(
        HuggingFaceEmbedding(model_name=settings.embedding_model_name)
    )

    result = evaluate(
        dataset=ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
    )
    scores = result.to_pandas().mean(numeric_only=True).to_dict()
    return {k: round(float(v), 4) for k, v in scores.items()}


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    top_k: int | None = None,
    with_ragas: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end RAG evaluation over a JSON QA benchmark."""
    settings = get_settings()
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))
    query_engine = get_query_engine(settings=settings, similarity_top_k=top_k)

    records: list[dict[str, Any]] = []
    hits: list[float] = []
    mrrs: list[float] = []
    latencies: list[float] = []

    for item in samples:
        start = time.perf_counter()
        response = ask_question(query_engine, item["question"])
        elapsed = time.perf_counter() - start

        sources = format_source_nodes(getattr(response, "source_nodes", []))
        contexts = [s["text"] for s in sources]
        metrics = compute_retrieval_metrics(contexts, item.get("expected_keywords", []))

        hits.append(metrics["hit"])
        mrrs.append(metrics["reciprocal_rank"])
        latencies.append(elapsed)

        records.append(
            {
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "answer": str(response.response),
                "contexts": contexts,
                "hit": metrics["hit"],
                "reciprocal_rank": metrics["reciprocal_rank"],
                "latency_s": round(elapsed, 3),
            }
        )

    summary: dict[str, Any] = {
        "num_questions": len(records),
        "top_k": top_k or settings.similarity_top_k,
        "hit_rate_at_k": round(sum(hits) / max(len(hits), 1), 4),
        "mrr_at_k": round(sum(mrrs) / max(len(mrrs), 1), 4),
        "avg_latency_s": round(sum(latencies) / max(len(latencies), 1), 3),
    }

    if with_ragas:
        logger.info("Computing RAGAS metrics...")
        summary["ragas"] = run_ragas_evaluation(records, settings)

    report = {"summary": summary, "records": records}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", output_path)
    return report


def main() -> None:
    """CLI entry point for running the RAG benchmark."""
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and generation quality.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--ragas", action="store_true", help="Also run RAGAS LLM-as-judge metrics.")
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        top_k=args.top_k,
        with_ragas=args.ragas,
    )
    print("\n=== EVALUATION SUMMARY ===")
    for key, value in report["summary"].items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
