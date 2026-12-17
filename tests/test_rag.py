"""Unit tests for configuration, deduplication, query wiring, and evaluation metrics."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from config import BASE_DIR, Settings
from eval.evaluate import compute_retrieval_metrics
from ingest import attach_file_hashes, filter_unindexed_files
from query import ask_question, get_query_engine
from rag_core import compute_file_sha256, format_source_nodes


class TestConfig(unittest.TestCase):
    def test_defaults_are_portable_and_relative(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.from_env()
            self.assertEqual(settings.pdf_directory, BASE_DIR / "pdfs")
            self.assertEqual(
                settings.sample_pdf_path,
                BASE_DIR / "sample_docs" / "rag_architecture_guide.pdf",
            )
            self.assertEqual(settings.qdrant_host, "localhost")
            self.assertEqual(settings.qdrant_port, 6333)

    def test_env_overrides(self) -> None:
        with patch.dict(
            os.environ,
            {
                "QDRANT_HOST": "qdrant-svc",
                "QDRANT_PORT": "6339",
                "SIMILARITY_TOP_K": "8",
                "OLLAMA_MODEL_NAME": "mistral:7b",
            },
            clear=False,
        ):
            settings = Settings.from_env()
            self.assertEqual(settings.qdrant_host, "qdrant-svc")
            self.assertEqual(settings.qdrant_port, 6339)
            self.assertEqual(settings.similarity_top_k, 8)
            self.assertEqual(settings.ollama_model_name, "mistral:7b")


class TestCoreAndDeduplication(unittest.TestCase):
    def test_sha256_and_filter_unindexed_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            file_a = root / "a.pdf"
            file_b = root / "b.pdf"
            file_a_dup = root / "a_copy.pdf"

            file_a.write_bytes(b"%PDF-1.4 content A")
            file_b.write_bytes(b"%PDF-1.4 content B")
            file_a_dup.write_bytes(b"%PDF-1.4 content A")

            hash_a = compute_file_sha256(file_a)
            hash_b = compute_file_sha256(file_b)
            self.assertNotEqual(hash_a, hash_b)

            # file_a already in Qdrant, file_a_dup shares hash with file_a
            to_ingest, skipped, hash_map = filter_unindexed_files(
                [file_a, file_b, file_a_dup],
                indexed_hashes={hash_a},
            )
            self.assertEqual([p.name for p in to_ingest], ["b.pdf"])
            self.assertEqual([p.name for p in skipped], ["a.pdf", "a_copy.pdf"])
            self.assertEqual(hash_map[str(file_b.resolve())], hash_b)

    def test_attach_file_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf = Path(tmpdir) / "doc.pdf"
            pdf.write_bytes(b"sample pdf bytes")
            doc = SimpleNamespace(metadata={"file_path": str(pdf)})

            attach_file_hashes([doc])
            self.assertEqual(doc.metadata["file_hash"], compute_file_sha256(pdf))

    def test_format_source_nodes(self) -> None:
        fake_node = SimpleNamespace(
            score=0.875,
            text="Chunk body",
            node=SimpleNamespace(metadata={"file_name": "guide.pdf", "page_label": "2"}),
        )
        formatted = format_source_nodes([fake_node])
        self.assertEqual(len(formatted), 1)
        self.assertEqual(formatted[0]["rank"], 1)
        self.assertEqual(formatted[0]["file_name"], "guide.pdf")
        self.assertEqual(formatted[0]["page_label"], "2")
        self.assertAlmostEqual(formatted[0]["score"], 0.875)
        self.assertEqual(formatted[0]["text"], "Chunk body")


class TestQueryPipeline(unittest.TestCase):
    def test_ask_question_rejects_blank_input(self) -> None:
        engine = MagicMock()
        with self.assertRaises(ValueError):
            ask_question(engine, "   ")
        engine.query.assert_not_called()

    @patch("query.create_qdrant_client")
    @patch("query.collection_exists", return_value=False)
    def test_get_query_engine_fails_cleanly_when_collection_missing(
        self, _mock_exists: MagicMock, _mock_client: MagicMock
    ) -> None:
        with self.assertRaises(RuntimeError):
            get_query_engine()

    @patch("query.build_query_engine")
    @patch("query.load_index")
    @patch("query.create_vector_store")
    @patch("query.create_llm")
    @patch("query.create_embedding_model")
    @patch("query.collection_exists", return_value=True)
    @patch("query.create_qdrant_client")
    def test_get_query_engine_wires_embed_model_and_top_k(
        self,
        mock_client: MagicMock,
        _mock_exists: MagicMock,
        mock_embed: MagicMock,
        mock_llm: MagicMock,
        mock_vs: MagicMock,
        mock_load_index: MagicMock,
        mock_build_qe: MagicMock,
    ) -> None:
        fake_embed = MagicMock()
        fake_vs = MagicMock()
        fake_index = MagicMock()
        fake_llm = MagicMock()
        mock_embed.return_value = fake_embed
        mock_vs.return_value = fake_vs
        mock_load_index.return_value = fake_index
        mock_llm.return_value = fake_llm
        mock_client.return_value = MagicMock()

        get_query_engine(similarity_top_k=7)

        mock_load_index.assert_called_once_with(
            vector_store=fake_vs,
            embed_model=fake_embed,
        )
        mock_build_qe.assert_called_once_with(
            index=fake_index,
            llm=fake_llm,
            similarity_top_k=7,
        )


class TestEvaluationMetrics(unittest.TestCase):
    def test_compute_retrieval_metrics_hit_and_mrr(self) -> None:
        chunks = [
            "Unrelated introduction text",
            "Chunks use 512 tokens and SentenceSplitter overlap",
            "Another chunk",
        ]
        res = compute_retrieval_metrics(chunks, ["512", "SentenceSplitter"])
        self.assertEqual(res["hit"], 1.0)
        self.assertAlmostEqual(res["reciprocal_rank"], 0.5)

    def test_compute_retrieval_metrics_miss(self) -> None:
        res = compute_retrieval_metrics(["Nothing relevant here"], ["SHA-256"])
        self.assertEqual(res["hit"], 0.0)
        self.assertEqual(res["reciprocal_rank"], 0.0)


if __name__ == "__main__":
    unittest.main()
