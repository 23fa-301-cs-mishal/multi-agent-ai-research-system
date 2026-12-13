import json
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

agent_tools_stub = ModuleType("Tools.agent_tools")
agent_tools_stub.search_uploaded_documents = None
with patch.dict(sys.modules, {"Tools.agent_tools": agent_tools_stub}):
    from Agent.supervisor import CombinedAnswerAgent, SupervisorAgent


class _StubLLM:
    def __init__(self, response):
        self.response = response
        self.prompt = ""

    def invoke(self, messages):
        self.prompt = messages[-1].content
        return self.response


class SupervisorContextTests(unittest.TestCase):
    def setUp(self):
        self.report = (
            "Computer graphics for medical visualization uses "
            "volume rendering and interactive 3D views."
        )
        self.state = {
            "user_message": "Can you make a diagram for it?",
            "conversation_history": [
                {
                    "role": "user",
                    "content": "Write a report on computer graphics in "
                    "medical visualization.",
                },
                {
                    "role": "assistant",
                    "content": self.report,
                },
            ],
            "prior_report_context": self.report,
        }

    def test_related_diagram_request_receives_saved_report_context(self):
        decision = {
            "task_type": "normal_qa",
            "query": "Create a diagram explaining the prior report.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(self.state)

        self.assertIn(self.report, classifier.prompt)
        self.assertTrue(routed_state["related_to_previous_research"])
        self.assertEqual(routed_state["prior_report_context"], self.report)

        answer_llm = _StubLLM("Here is a diagram based on the report.")
        result = CombinedAnswerAgent(answer_llm)(routed_state)

        self.assertIn(self.report, answer_llm.prompt)
        self.assertIn(
            "Create a diagram explaining the prior report.",
            answer_llm.prompt,
        )
        self.assertEqual(result["workflow_status"], "completed")

    def test_unrelated_question_does_not_receive_prior_report(self):
        decision = {
            "task_type": "normal_qa",
            "query": "What is photosynthesis?",
            "requested_paper_count": 10,
            "reuse_prior_research": False,
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "user_message": "What is photosynthesis?",
            }
        )

        self.assertFalse(routed_state["related_to_previous_research"])
        self.assertEqual(routed_state["prior_report_context"], "")

        answer_llm = _StubLLM("Photosynthesis converts light energy.")
        CombinedAnswerAgent(answer_llm)(routed_state)

        self.assertNotIn(self.report, answer_llm.prompt)

    def test_related_analysis_question_receives_saved_report_context(self):
        decision = {
            "task_type": "normal_qa",
            "query": "Explain the methods compared in the prior report.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "user_message": "Which methods did the report compare?",
            }
        )

        self.assertTrue(routed_state["related_to_previous_research"])
        answer_llm = _StubLLM("The report compared several methods.")
        CombinedAnswerAgent(answer_llm)(routed_state)

        self.assertIn(self.report, answer_llm.prompt)
        self.assertIn(
            "Explain the methods compared in the prior report.",
            answer_llm.prompt,
        )

    def test_candidate_paper_reference_routes_to_retriever(self):
        candidate = {
            "metadata": {
                "title": "Unprocessed candidate paper",
                "authors": ["A. Author"],
                "year": 2024,
                "doi": "10.1000/example",
            }
        }
        decision = {
            "task_type": "normal_qa",
            "query": "Compare the report with Unprocessed candidate paper.",
            "requested_paper_count": 10,
            "reuse_prior_research": False,
            "referenced_paper_numbers": [1],
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "research_papers": [candidate],
                "user_message": "Compare my report to paper 1.",
            }
        )

        self.assertIn("1. Unprocessed candidate paper", classifier.prompt)
        self.assertEqual(routed_state["requested_paper_numbers"], [1])
        self.assertEqual(routed_state["next_agent"], "retriever_agent")
        self.assertEqual(routed_state["output_mode"], "answer")

    def test_processing_additional_papers_continues_report_workflow(self):
        candidates = [
            {"metadata": {"title": f"Candidate Paper {number}"}}
            for number in range(1, 8)
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "Continue the prior report using candidate papers 5 to 7.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
            "referenced_paper_numbers": [5, 6, 7],
            "paper_reference_confidence": "high",
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "user_message": "Process papers 5 to 7.",
                "research_papers": candidates,
                "selected_papers": candidates[:4],
                "processed_papers": candidates[:4],
                "ingested_paper_chunks": {"prior-paper": 2},
            }
        )

        self.assertEqual(routed_state["requested_paper_numbers"], [5, 6, 7])
        self.assertEqual(routed_state["next_agent"], "retriever_agent")
        self.assertEqual(routed_state["output_mode"], "report")
        self.assertTrue(routed_state["related_to_previous_research"])

    def test_paper_number_range_includes_every_number(self):
        candidates = [
            {"metadata": {"title": f"Candidate Paper {number}"}}
            for number in range(1, 8)
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "Process the selected papers.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
            "referenced_paper_numbers": [5, 6, 7],
            "paper_reference_confidence": "high",
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "user_message": "Process papers 5 to 7.",
                "research_papers": candidates,
                "selected_papers": candidates[:4],
                "processed_papers": candidates[:4],
                "ingested_paper_chunks": {"prior-paper": 2},
            }
        )

        self.assertEqual(routed_state["requested_paper_numbers"], [5, 6, 7])
        self.assertEqual(routed_state["output_mode"], "report")


    def test_report_confirmation_reuses_previously_processed_papers(self):
        candidates = [
            {"metadata": {"title": f"Candidate Paper {number}"}}
            for number in range(1, 8)
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "Continue the prior research report using the selected papers.",
            "requested_paper_count": 10,
            "reuse_prior_research": False,
            "referenced_paper_numbers": [],
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "user_message": "Yes, make its report.",
                "research_papers": candidates,
                "selected_papers": candidates[4:7],
                "processed_papers": candidates[4:7],
                "ingested_paper_chunks": {
                    "paper-5": 3,
                    "paper-6": 2,
                    "paper-7": 4,
                },
            }
        )

        self.assertEqual(routed_state["output_mode"], "report")
        self.assertEqual(routed_state["next_agent"], "retriever_agent")
        self.assertTrue(routed_state["related_to_previous_research"])

        combined = CombinedAnswerAgent(_StubLLM("unused"))({
            **routed_state,
            "retrieved_context": "Evidence from the selected papers.",
            "retrieved_chunks": [],
        })
        self.assertEqual(combined["next_agent"], "writer_agent")
        self.assertEqual(
            combined["workflow_status"],
            "combined_evidence_ready",
        )


    def test_exact_paper_title_overrides_incorrect_model_number(self):
        candidates = [
            {"metadata": {"title": "First Candidate: A Specific Method"}},
            {"metadata": {"title": "Second Candidate: A Different Method"}},
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "Compare the report with Second Candidate.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
            "referenced_paper_numbers": [2],
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "research_papers": candidates,
                "user_message": (
                    "Compare my report with First Candidate: A Specific Method."
                ),
            }
        )

        self.assertEqual(routed_state["requested_paper_numbers"], [1])
        self.assertIn(
            "Confirmed candidate paper(s): First Candidate: A Specific Method",
            routed_state["query"],
        )
        self.assertNotIn(
            "Second Candidate",
            routed_state["query"],
        )
        self.assertEqual(routed_state["next_agent"], "retriever_agent")

    def test_unverified_model_paper_guess_requests_clarification(self):
        candidates = [
            {"metadata": {"title": "First Candidate: A Specific Method"}},
            {"metadata": {"title": "Second Candidate: A Different Method"}},
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "Compare the report with the second candidate.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
            "referenced_paper_numbers": [2],
            "paper_reference_confidence": "low",
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "research_papers": candidates,
                "user_message": "Compare my report to that paper.",
            }
        )

        self.assertEqual(
            routed_state["workflow_status"],
            "paper_reference_clarification",
        )
        self.assertNotEqual(routed_state["next_agent"], "retriever_agent")
        self.assertIn("First Candidate", routed_state["answer"])
        self.assertIn("Second Candidate", routed_state["answer"])

    def test_natural_paper_description_uses_confident_model_resolution(self):
        candidates = [
            {
                "metadata": {
                    "title": (
                        "Identifying the Primary Dimensions of DevSecOps: "
                        "A Multi-vocal Literature Review"
                    ),
                    "authors": ["Xiaofan Zhao", "Tony Clear"],
                }
            },
            {
                "metadata": {
                    "title": (
                        "Defining DevSecOps and the Missing Global Dimension: "
                        "A Multi-vocal Literature Review"
                    ),
                    "authors": ["Xiaofan Zhao", "Tony Clear"],
                }
            },
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "Compare the report with the global-dimension study.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
            "referenced_paper_numbers": [2],
            "paper_reference_confidence": "high",
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "research_papers": candidates,
                "user_message": (
                    "Compare my report with the study about the missing "
                    "worldwide dimension in DevSecOps."
                ),
            }
        )

        self.assertEqual(routed_state["requested_paper_numbers"], [2])
        self.assertEqual(routed_state["next_agent"], "retriever_agent")
        self.assertIn(
            "Defining DevSecOps and the Missing Global Dimension",
            routed_state["query"],
        )

    def test_conflicting_title_and_paper_number_requests_clarification(self):
        candidates = [
            {"metadata": {"title": "First Candidate: A Specific Method"}},
            {"metadata": {"title": "Second Candidate: A Different Method"}},
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "Compare the report to paper 2.",
            "requested_paper_count": 10,
            "reuse_prior_research": True,
            "referenced_paper_numbers": [2],
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "research_papers": candidates,
                "user_message": (
                    "Compare my report to paper 2, First Candidate: "
                    "A Specific Method."
                ),
            }
        )

        self.assertEqual(
            routed_state["workflow_status"],
            "paper_reference_clarification",
        )
        self.assertNotEqual(routed_state["next_agent"], "retriever_agent")
        self.assertIn("do not match", routed_state["answer"])

    def test_natural_number_forms_answer_pending_paper_clarification(self):
        candidates = [
            {"metadata": {"title": f"Candidate Paper {number}"}}
            for number in range(1, 8)
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "7",
            "requested_paper_count": 10,
            "reuse_prior_research": False,
            "referenced_paper_numbers": [7],
            "paper_reference_confidence": "high",
        }
        for reply in ("7", "paper 7", "the 7th one", "the seventh one"):
            with self.subTest(reply=reply):
                classifier = _StubLLM(json.dumps(decision))
                routed_state = SupervisorAgent(classifier)(
                    {
                        **self.state,
                        "research_papers": candidates,
                        "user_message": reply,
                        "pending_paper_query": (
                            "Compare my report to that paper."
                        ),
                    }
                )

                self.assertEqual(routed_state["requested_paper_numbers"], [7])
                self.assertEqual(routed_state["next_agent"], "retriever_agent")
                self.assertEqual(
                    routed_state["user_message"],
                    "Compare my report to that paper.",
                )
                self.assertIn("Candidate Paper 7", routed_state["query"])
                self.assertEqual(routed_state["pending_paper_query"], "")

    def test_natural_ordinal_reference_uses_model_resolution(self):
        candidates = [
            {"metadata": {"title": f"Candidate Paper {number}"}}
            for number in range(1, 8)
        ]
        decision = {
            "task_type": "normal_qa",
            "query": "Compare the report with a candidate paper.",
            "requested_paper_count": 10,
            "reuse_prior_research": False,
            "referenced_paper_numbers": [7],
            "paper_reference_confidence": "high",
        }
        classifier = _StubLLM(json.dumps(decision))
        routed_state = SupervisorAgent(classifier)(
            {
                **self.state,
                "research_papers": candidates,
                "user_message": "Compare my report with the 7th one.",
            }
        )

        self.assertEqual(routed_state["requested_paper_numbers"], [7])
        self.assertEqual(routed_state["next_agent"], "retriever_agent")
        self.assertIn("Candidate Paper 7", routed_state["query"])
        self.assertEqual(
            routed_state["workflow_status"],
            "running",
        )


if __name__ == "__main__":
    unittest.main()
