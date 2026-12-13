import unittest
from types import SimpleNamespace

from Tools.query_expansion import QueryExpansionService


class _StubLLM:
    def __init__(self):
        self.calls = 0
        self.messages = []

    def invoke(self, messages):
        self.calls += 1
        self.messages.append(messages)
        return SimpleNamespace(content="expanded research query")


class QueryExpansionServiceTests(unittest.TestCase):
    def test_expansion_limits_are_isolated_by_configured_thread(self):
        service = QueryExpansionService()
        llm = _StubLLM()
        tool = service.create_tool(llm)

        self.assertNotIn("config", tool.args)

        for _ in range(3):
            result = tool.invoke(
                {"original_topic": "research", "previous_queries": []},
                config={"configurable": {"thread_id": "thread-a"}},
            )
            self.assertEqual(result, "expanded research query")

        capped_result = tool.invoke(
            {"original_topic": "research", "previous_queries": []},
            config={"configurable": {"thread_id": "thread-a"}},
        )
        self.assertEqual(capped_result, "Maximum of 3 query expansions reached.")

        other_thread_result = tool.invoke(
            {"original_topic": "research", "previous_queries": []},
            config={"configurable": {"thread_id": "thread-b"}},
        )
        self.assertEqual(other_thread_result, "expanded research query")
        self.assertEqual(llm.calls, 4)

        service.reset_query_expansion_count("thread-a")
        reset_result = tool.invoke(
            {"original_topic": "research", "previous_queries": []},
            config={"configurable": {"thread_id": "thread-a"}},
        )
        self.assertEqual(reset_result, "expanded research query")

    def test_selected_paper_titles_are_given_to_expansion_model(self):
        service = QueryExpansionService()
        llm = _StubLLM()
        tool = service.create_tool(llm)
        title = "Verified numerical computations for large-scale linear systems"

        result = tool.invoke(
            {
                "original_topic": "numerical computing advances and limitations",
                "previous_queries": [],
                "selected_paper_titles": [title],
            },
            config={"configurable": {"thread_id": "thread-a"}},
        )

        self.assertEqual(result, "expanded research query")
        self.assertIn(title, llm.messages[0][1].content)


if __name__ == "__main__":
    unittest.main()
