import sys
import unittest
from types import ModuleType
from unittest.mock import patch


class _ToolStub:
    def __init__(self):
        self.calls = []
        self.result = {}

    def invoke(self, payload, config=None):
        self.calls.append(payload)
        return self.result


agent_tools_stub = ModuleType("Tools.agent_tools")
for tool_name in (
    "selected_url_retriever",
    "academic_rag_statistics",
    "scrape_selected_papers",
    "ingest_academic_papers",
):
    setattr(agent_tools_stub, tool_name, _ToolStub())

academic_rag_stub = ModuleType("Tools.academic_rag")


class _AcademicRagServiceStub:
    def __init__(self):
        self.statistics = {}

    def get_retrieval_statistics(self, thread_id):
        return self.statistics.get(thread_id or "default", {})


academic_rag_stub.academic_rag_service = _AcademicRagServiceStub()

query_expansion_stub = ModuleType("Tools.query_expansion")
query_expansion_stub.reset_query_expansion_count = lambda *_args: None

with patch.dict(
    sys.modules,
    {
        "Tools.agent_tools": agent_tools_stub,
        "Tools.academic_rag": academic_rag_stub,
        "Tools.query_expansion": query_expansion_stub,
    },
):
    from Agent import retriever as retriever_module


class RequestedPaperPreparationTests(unittest.TestCase):
    def setUp(self):
        self.scrape_tool = _ToolStub()
        self.ingest_tool = _ToolStub()
        self.scrape_patch = patch.object(
            retriever_module, "scrape_selected_papers", self.scrape_tool
        )
        self.ingest_patch = patch.object(
            retriever_module, "ingest_academic_papers", self.ingest_tool
        )
        self.scrape_patch.start()
        self.ingest_patch.start()
        self.addCleanup(self.scrape_patch.stop)
        self.addCleanup(self.ingest_patch.stop)
        self.candidate = {
            "metadata": {
                "title": "Unprocessed candidate paper",
                "openalex_id": "W123456",
                "pdf_url": "https://example.test/paper.pdf",
            }
        }

    def test_scrapes_and_indexes_referenced_unprocessed_candidate(self):
        scraped = {
            "content": "Full paper text for evidence-based comparison.",
            "metadata": {
                **self.candidate["metadata"],
                "extraction_pdf_url": "https://example.test/paper.pdf",
            },
        }
        self.scrape_tool.result = {
            "scraped_papers": [scraped],
            "failed_papers": [],
        }
        self.ingest_tool.result = {
            "processed": 1,
            "skipped": 0,
            "failed": 0,
            "paper_chunk_counts": {"openalex:w123456": 4},
        }
        state = {
            "requested_paper_numbers": [1],
            "research_papers": [self.candidate],
            "selected_papers": [],
            "processed_papers": [],
            "ingested_paper_chunks": {},
        }

        updates, error = retriever_module.RetrieverAgent(None, None).prepare_requested_papers(state)

        self.assertEqual(error, "")
        self.assertEqual(self.scrape_tool.calls, [{"papers": [self.candidate]}])
        self.assertEqual(len(self.ingest_tool.calls), 1)
        self.assertEqual(
            updates["selected_papers"],
            [self.candidate],
        )
        self.assertEqual(updates["processed_papers"], [scraped])
        self.assertEqual(
            updates["ingested_paper_chunks"],
            {"openalex:w123456": 4},
        )

    def test_does_not_rescrape_paper_already_processed(self):
        processed = {
            "content": "Previously scraped content.",
            "metadata": {
                **self.candidate["metadata"],
                "extraction_pdf_url": "https://example.test/paper.pdf",
            },
        }
        state = {
            "requested_paper_numbers": [1],
            "research_papers": [self.candidate],
            "selected_papers": [],
            "processed_papers": [processed],
            "ingested_paper_chunks": {"openalex:w123456": 4},
        }

        updates, error = retriever_module.RetrieverAgent(None, None).prepare_requested_papers(state)

        self.assertEqual(error, "")
        self.assertEqual(self.scrape_tool.calls, [])
        self.assertEqual(self.ingest_tool.calls, [])
        self.assertEqual(updates["selected_papers"], [self.candidate])
        self.assertEqual(updates["processed_papers"], [processed])

    def test_scrape_failure_stops_comparison_with_clear_error(self):
        self.scrape_tool.result = {
            "scraped_papers": [],
            "failed_papers": [{
                "title": "Unprocessed candidate paper",
                "reason": "No PDF URL available.",
            }],
        }
        state = {
            "requested_paper_numbers": [1],
            "research_papers": [self.candidate],
            "selected_papers": [],
            "processed_papers": [],
        }

        updates, error = retriever_module.RetrieverAgent(None, None).prepare_requested_papers(state)

        self.assertEqual(updates, {})
        self.assertIn("can't make a reliable comparison", error)
        self.assertIn("Unprocessed candidate paper", error)
        self.assertEqual(self.ingest_tool.calls, [])

    def test_retriever_uses_newly_scraped_paper_url(self):
        scraped = {
            "content": "Full paper text for evidence-based comparison.",
            "metadata": {
                **self.candidate["metadata"],
                "extraction_pdf_url": "https://example.test/paper.pdf",
            },
        }
        self.scrape_tool.result = {
            "scraped_papers": [scraped],
            "failed_papers": [],
        }
        self.ingest_tool.result = {
            "processed": 1,
            "skipped": 0,
            "failed": 0,
            "paper_chunk_counts": {"openalex:w123456": 4},
        }
        query = "Compare my report to paper 1"
        retrieval_tool = _ToolStub()
        retrieval_tool.result = "Retrieved evidence."
        statistics_tool = _ToolStub()
        statistics_tool.result = "No collection statistics."
        query_expansion_tool = _ToolStub()
        query_expansion_tool.result = query
        state = {
            "requested_paper_numbers": [1],
            "research_papers": [self.candidate],
            "selected_papers": [],
            "processed_papers": [],
            "ingested_paper_chunks": {},
            "query": query,
            "thread_id": "thread-1",
            "output_mode": "answer",
        }
        academic_rag_stub.academic_rag_service.statistics = {
            "thread-1": {
                "query": query,
                "chunks": [{
                    "chunk_id": "chunk-1",
                    "paper_id": "openalex:w123456",
                    "chunk_text": "Evidence from the paper.",
                    "source_url": "https://example.test/paper.pdf",
                    "normalized_score": 0.9,
                }],
                "papers": [{
                    "paper_id": "openalex:w123456",
                    "total_retrieved_chunks": 1,
                }],
            }
        }
        self.addCleanup(
            setattr,
            academic_rag_stub.academic_rag_service,
            "statistics",
            {},
        )
        with (
            patch.object(
                retriever_module, "selected_url_retriever", retrieval_tool
            ),
            patch.object(
                retriever_module, "academic_rag_statistics", statistics_tool
            ),
        ):
            agent = retriever_module.RetrieverAgent(
                llm=None, query_expansion=query_expansion_tool
            )
            result = agent(state)

        self.assertEqual(result["workflow_status"], "retrieval_complete")
        self.assertEqual(
            query_expansion_tool.calls[0]["selected_paper_titles"],
            ["Unprocessed candidate paper"],
        )
        self.assertEqual(
            retrieval_tool.calls[0]["selected_urls"],
            ["https://example.test/paper.pdf"],
        )
        self.assertEqual(
            result["retrieved_chunks"][0]["metadata"]["paper_metadata"]["title"],
            "Unprocessed candidate paper",
        )


if __name__ == "__main__":
    unittest.main()
