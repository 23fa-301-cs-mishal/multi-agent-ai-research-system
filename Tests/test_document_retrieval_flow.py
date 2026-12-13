import json
import sys
from types import ModuleType
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document


class _StubLLM:
    def __init__(self, response):
        self.response = response
        self.prompt = ""

    def invoke(self, messages):
        self.prompt = messages[-1].content
        return self.response


class _FakeDocumentRAGService:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, thread_id, k=15, candidate_k=70, document_ids=None):
        self.calls.append({
            "query": query,
            "thread_id": thread_id,
            "document_ids": document_ids,
        })
        return (
            f"[Document ID: doc-1 | Source: alpha.pdf | Chunk: 1]\n"
            f"Alpha result for {query}\n\n"
            f"[Document ID: doc-2 | Source: beta.pdf | Chunk: 1]\n"
            f"Beta result for {query}"
        )


class DocumentRetrievalFlowTests(unittest.TestCase):
    def test_multi_document_qa_passes_all_ids_and_thread_to_combined_answer(self):
        fake_rag = _FakeDocumentRAGService()
        agent_tools_stub = ModuleType("Tools.agent_tools")

        def _fake_tool_invoke(tool_input):
            return fake_rag.retrieve(
                query=tool_input["query"],
                thread_id=tool_input.get("thread_id") or "default",
                document_ids=tool_input.get("document_ids"),
            )

        tool_mock = MagicMock()
        tool_mock.invoke.side_effect = _fake_tool_invoke
        agent_tools_stub.search_uploaded_documents = tool_mock

        with patch.dict(sys.modules, {"Tools.agent_tools": agent_tools_stub}):
            if "Agent.supervisor" in sys.modules:
                del sys.modules["Agent.supervisor"]
            from Agent.supervisor import (
                CombinedAnswerAgent,
                DocumentRetrievalAgent,
                SupervisorAgent,
            )

        decision = {
            "task_type": "document_qa",
            "query": "Compare alpha and beta uploaded files.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
        }
        state = {
            "thread_id": "thread-docs-1",
            "user_message": "Compare my uploaded documents.",
            "uploaded_documents": [
                {"document_id": "doc-1", "filename": "alpha.pdf"},
                {"document_id": "doc-2", "filename": "beta.pdf"},
            ],
            "selected_papers": [{"metadata": {"title": "Old Paper"}}],
            "ingested_paper_chunks": {"old-paper": 3},
        }
        routed = SupervisorAgent(_StubLLM(json.dumps(decision)))(state)
        self.assertEqual(routed["task_type"], "document_qa")
        self.assertEqual(routed["next_agent"], "document_retrieval")

        doc_state = {**state, **routed}
        retrieved = DocumentRetrievalAgent(_StubLLM("unused"))(doc_state)
        self.assertEqual(retrieved["next_agent"], "combined_answer")
        self.assertEqual(
            fake_rag.calls,
            [{
                "query": "Compare alpha and beta uploaded files.",
                "thread_id": "thread-docs-1",
                "document_ids": ["doc-1", "doc-2"],
            }],
        )

        answer_llm = _StubLLM("Both alpha.pdf and beta.pdf cover the topic.")
        combined = CombinedAnswerAgent(answer_llm)({**doc_state, **retrieved})
        self.assertEqual(combined["workflow_status"], "completed")
        self.assertIn("Alpha result", answer_llm.prompt)
        self.assertIn("Beta result", answer_llm.prompt)

    def test_document_and_academic_followup_visits_doc_retrieval_then_retriever_then_combined(self):
        fake_rag = _FakeDocumentRAGService()
        agent_tools_stub = ModuleType("Tools.agent_tools")
        tool_mock = MagicMock()
        tool_mock.invoke.side_effect = lambda inp: fake_rag.retrieve(
            query=inp["query"],
            thread_id=inp.get("thread_id") or "default",
            document_ids=inp.get("document_ids"),
        )
        agent_tools_stub.search_uploaded_documents = tool_mock

        with patch.dict(sys.modules, {"Tools.agent_tools": agent_tools_stub}):
            if "Agent.supervisor" in sys.modules:
                del sys.modules["Agent.supervisor"]
            from Agent.supervisor import (
                CombinedAnswerAgent,
                DocumentRetrievalAgent,
                SupervisorAgent,
            )

        decision = {
            "task_type": "document_and_academic",
            "query": "Compare the uploaded docs with the selected academic papers.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
        }
        state = {
            "thread_id": "thread-combo-1",
            "user_message": "Compare my uploaded documents with those papers.",
            "uploaded_documents": [
                {"document_id": "doc-1", "filename": "alpha.pdf"},
                {"document_id": "doc-2", "filename": "beta.pdf"},
            ],
            "selected_papers": [{"metadata": {"title": "Selected Paper"}}],
            "ingested_paper_chunks": {"selected-paper": 4},
        }

        routed = SupervisorAgent(_StubLLM(json.dumps(decision)))(state)
        self.assertEqual(routed["task_type"], "document_and_academic")
        self.assertTrue(routed["reuse_prior_papers"])
        self.assertEqual(routed["next_agent"], "document_retrieval")

        doc_state = {**state, **routed}
        retrieved = DocumentRetrievalAgent(_StubLLM("unused"))(doc_state)
        self.assertEqual(retrieved["next_agent"], "retriever_agent")
        self.assertIn("Alpha result", retrieved["uploaded_document_text"])

        answer_llm = _StubLLM("Combined answer using both sources.")
        combined = CombinedAnswerAgent(answer_llm)({
            **doc_state,
            **retrieved,
            "retrieved_context": "Academic chunk from Selected Paper.",
            "retrieved_chunks": [],
        })
        self.assertEqual(combined["workflow_status"], "completed")
        self.assertIn("UPLOADED DOCUMENT EVIDENCE:", answer_llm.prompt)
        self.assertIn("ACADEMIC RESEARCH EVIDENCE:", answer_llm.prompt)

    def test_select_final_chunks_represents_multiple_documents(self):
        fake_store = MagicMock()
        fake_store._collection.metadata = {"hnsw:space": "cosine"}
        with (
            patch("langchain_chroma.Chroma", return_value=fake_store),
            patch("langchain_huggingface.HuggingFaceEmbeddings"),
            patch("sentence_transformers.CrossEncoder"),
        ):
            import Tools.Rag as rag_mod

        reranked = [
            (Document(page_content="A1", metadata={"document_id": "doc-1"}), 9.0),
            (Document(page_content="A2", metadata={"document_id": "doc-1"}), 8.5),
            (Document(page_content="A3", metadata={"document_id": "doc-1"}), 8.0),
            (Document(page_content="B1", metadata={"document_id": "doc-2"}), 7.0),
        ]
        selected = rag_mod.select_final_chunks(reranked, k=3)
        selected_doc_ids = {doc.metadata["document_id"] for doc, _ in selected}
        self.assertEqual(len(selected), 3)
        self.assertEqual(selected_doc_ids, {"doc-1", "doc-2"})


if __name__ == "__main__":
    unittest.main()
