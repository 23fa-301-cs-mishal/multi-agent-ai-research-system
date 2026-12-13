import importlib
import unittest
from unittest.mock import patch


class _FakeVectorStore:
    def __init__(self):
        self.added_documents = []
        self._collection = type(
            "Collection",
            (),
            {"metadata": {"hnsw:space": "cosine"}},
        )()

    def add_documents(self, documents, ids=None):
        self.added_documents.extend(documents)

    def get(self, **_kwargs):
        return {"ids": [], "documents": [], "metadatas": []}


class RAGServiceEncapsulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        document_store = _FakeVectorStore()
        academic_store = _FakeVectorStore()
        with (
            patch(
                "langchain_chroma.Chroma",
                side_effect=[document_store, academic_store],
            ),
            patch("langchain_huggingface.HuggingFaceEmbeddings"),
            patch("sentence_transformers.CrossEncoder"),
        ):
            cls.document_rag = importlib.import_module("Tools.Rag")
            cls.academic_rag = importlib.import_module(
                "Tools.academic_rag"
            )

    def test_document_service_passes_its_resources_to_operations(self):
        service = object.__new__(self.document_rag.DocumentRAGService)
        vectorstore = object()
        cross_encoder = object()
        service._vectorstore = vectorstore
        service._cross_encoder = cross_encoder

        with patch.object(
            self.document_rag,
            "_retrieve_from_rag",
            return_value="retrieved",
        ) as retrieve:
            result = service.retrieve("query", "thread-1")

        self.assertEqual(result, "retrieved")
        retrieve.assert_called_once_with(
            vectorstore,
            cross_encoder,
            "query",
            "thread-1",
            15,
            70,
            None,
        )

    def test_academic_service_passes_its_resources_to_operations(self):
        service = object.__new__(self.academic_rag.AcademicRAGService)
        vectorstore = object()
        cross_encoder = object()
        statistics = {}
        service._vectorstore = vectorstore
        service._cross_encoder = cross_encoder
        service._retrieval_statistics = statistics

        with patch.object(
            self.academic_rag,
            "_retrieve_from_academic_rag",
            return_value="retrieved",
        ) as retrieve:
            result = service.retrieve("query", "thread-1")

        self.assertEqual(result, "retrieved")
        retrieve.assert_called_once_with(
            vectorstore,
            cross_encoder,
            statistics,
            "query",
            "thread-1",
            15,
            70,
        )


if __name__ == "__main__":
    unittest.main()
