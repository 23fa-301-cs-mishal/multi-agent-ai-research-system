import unittest

from Agent.node import PauseController, PauseRequested


class _StubLLM:
    def stream(self, _messages):
        yield "Hello"
        yield " world"


class PauseControllerTests(unittest.TestCase):
    def test_completed_operation_is_reused_after_resume(self):
        cache = {}
        calls = []

        first = PauseController.execute_node_with_pause(
            lambda: False,
            cache,
            lambda: PauseController.run_cached_operation(
                lambda: calls.append("called") or "result"
            ),
        )
        resumed = PauseController.execute_node_with_pause(
            lambda: False,
            cache,
            lambda: PauseController.run_cached_operation(
                lambda: calls.append("called again") or "new result"
            ),
        )

        self.assertEqual(first, "result")
        self.assertEqual(resumed, "result")
        self.assertEqual(calls, ["called"])

    def test_checkpoint_raises_when_pause_is_requested(self):
        with self.assertRaises(PauseRequested):
            PauseController.execute_node_with_pause(
                lambda: True, {}, lambda: None
            )

    def test_stream_llm_text_preserves_chunks_and_callback(self):
        chunks = []
        response = PauseController.execute_node_with_pause(
            lambda: False,
            {},
            lambda: PauseController.invoke_llm_with_pause(
                _StubLLM(), [], on_chunk=chunks.append
            ),
        )
        result = response.strip()

        self.assertEqual(result, "Hello world")
        self.assertEqual(chunks, ["Hello", " world"])


if __name__ == "__main__":
    unittest.main()
