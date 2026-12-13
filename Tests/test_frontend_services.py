import unittest

from Frontend.auth_service import FrontendAuthService
from Frontend.research_user import ResearchUser


class _StubClient:
    def __init__(self):
        self.token = None
        self.login_result = {"token": "login-token", "user": {"id": 7}}
        self.signup_result = {"token": "signup-token", "user": {"id": 8}}
        self.calls = []

    @property
    def has_token(self):
        return bool(self.token)

    def login_request(self, email, password):
        self.calls.append(("login", email, password))
        return self.login_result

    def signup_request(self, email, password, name):
        self.calls.append(("signup", email, password, name))
        return self.signup_result

    def set_token(self, token):
        self.token = token

    def stream_chat(self, thread_id, question, model):
        self.calls.append(("chat", thread_id, question, model))
        return []

    def export_report(
        self, thread_id, model, file_format, report_content=None
    ):
        self.calls.append((
            "report_download",
            thread_id,
            model,
            file_format,
            report_content,
        ))
        return b"report", "research_report.tex"


class FrontendServiceTests(unittest.TestCase):
    def test_auth_service_updates_client_token_without_session_state(self):
        client = _StubClient()
        session_state = {}
        auth = FrontendAuthService(client, session_state=session_state)
        auth.initialize_session()
        self.assertFalse(auth.is_authenticated())

        login_result = auth.login("user@example.com", "password")
        self.assertEqual(login_result["token"], "login-token")
        self.assertTrue(client.has_token)
        self.assertTrue(auth.is_authenticated())
        self.assertEqual(session_state["user"]["id"], 7)

        signup_result = auth.signup(
            "new@example.com", "password", "Researcher"
        )
        self.assertEqual(signup_result["token"], "signup-token")
        self.assertTrue(client.has_token)
        self.assertEqual(session_state["user"]["id"], 8)

        auth.logout()
        self.assertFalse(client.has_token)
        self.assertFalse(auth.is_authenticated())

    def test_user_keeps_identity_and_uses_injected_client(self):
        client = _StubClient()
        user = ResearchUser.from_dict(
            {
                "id": 7,
                "email": "user@example.com",
                "name": "Researcher",
            },
            client,
        )

        self.assertEqual(user.email, "user@example.com")
        self.assertEqual(user.get_user()["id"], 7)
        self.assertFalse(hasattr(user, "_research_service"))
        self.assertFalse(hasattr(user, "login"))
        self.assertTrue(hasattr(user, "query"))
        user.set_user({"id": 9, "email": "updated@example.com"})
        self.assertEqual(user.get_user()["id"], 9)

    def test_report_download_uses_selected_report_and_model(self):
        client = _StubClient()
        user = ResearchUser(client, selected_model="model-a")

        result = user.download_report(
            "thread-1",
            file_format="latex",
            report_content="# Selected report",
        )

        self.assertEqual(result, (b"report", "research_report.tex"))
        self.assertEqual(
            client.calls[-1],
            (
                "report_download",
                "thread-1",
                "model-a",
                "latex",
                "# Selected report",
            ),
        )


if __name__ == "__main__":
    unittest.main()
