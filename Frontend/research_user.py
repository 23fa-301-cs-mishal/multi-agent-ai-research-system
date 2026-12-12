from collections.abc import Iterable
from typing import Any


class ResearchUser:
    """Frontend user actions with explicit public identity fields."""

    DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"

    def __init__(
        self,
        client=None,
        id: int | None = None,
        email: str | None = None,
        name: str | None = None,
        created_at: str | None = None,
    ):
        self._client = client
        self.id = id
        self.email = email
        self.name = name
        self.created_at = created_at
        self._selected_model = self.DEFAULT_MODEL

    def _require_client(self):
        if self._client is None:
            raise RuntimeError("A research client is required for this action.")
        return self._client

    def _resolve_model(self, model: str | None = None) -> str:
        return model or self._selected_model

    def get_user(self) -> dict:
        """Return the public identity fields used by the session."""
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "created_at": self.created_at,
        }

    def set_user(self, user: dict | None) -> None:
        """Set public identity fields from an API user response."""
        if user is not None and not isinstance(user, dict):
            raise TypeError("user must be a dictionary or None")
        user = user or {}
        self.id = user.get("id")
        self.email = user.get("email")
        self.name = user.get("name")
        self.created_at = user.get("created_at")

    @property
    def selected_model(self) -> str:
        return self._selected_model

    @selected_model.setter
    def selected_model(self, model: str) -> None:
        self.select_model(model)

    def login(self, email: str, password: str) -> dict:
        result = self._require_client().login_request(email, password)
        self._remember_auth_result(result)
        return result

    def signup(self, email: str, password: str, name: str | None = None) -> dict:
        result = self._require_client().signup_request(email, password, name)
        self._remember_auth_result(result)
        return result

    def _remember_auth_result(self, result: dict | None) -> None:
        if isinstance(result, dict) and result.get("token"):
            self.set_user(result.get("user"))
            if self._client is not None and hasattr(self._client, "set_token"):
                self._client.set_token(result["token"])
            from Frontend.auth_session import AuthSession

            AuthSession.set_authenticated(result["token"], self.get_user())

    def logout(self) -> None:
        """End this user's authenticated Streamlit session."""
        self.set_user(None)
        if self._client is not None and hasattr(self._client, "set_token"):
            self._client.set_token(None)
        from Frontend.auth_session import AuthSession

        AuthSession.clear()

    def query(self, thread_id: str, question: str, model: str | None = None):
        """Send a question through the existing supervisor and research graph."""
        return self._require_client().stream_chat(
            thread_id, question, self._resolve_model(model)
        )

    def generate_report(
        self, thread_id: str, topic: str, model: str | None = None
    ):
        """Request a report using the same supervisor and report workflow."""
        topic = (topic or "").strip()
        if not topic:
            raise ValueError("A report topic is required.")
        request = f"Generate a comprehensive research report on {topic}."
        return self.query(thread_id, request, model)

    def download_report(
        self, thread_id: str, file_format: str = "md", model: str | None = None
    ):
        return self._require_client().export_report(
            thread_id, self._resolve_model(model), file_format
        )

    def download_conversation(
        self, thread_id: str, file_format: str = "md", model: str | None = None
    ):
        return self._require_client().export_conversation(
            thread_id, self._resolve_model(model), file_format
        )

    def pause(self, thread_id: str):
        return self._require_client().pause(thread_id)

    def resume(
        self, thread_id: str, resume_value: Any = True, model: str | None = None
    ):
        return self._require_client().stream_resume(
            thread_id, self._resolve_model(model), resume_value
        )

    def select_model(self, model: str) -> str:
        model = (model or "").strip()
        if not model:
            raise ValueError("A model must be selected.")
        self._selected_model = model
        return model

    def upload_document(
        self, thread_id: str, filename: str, data: bytes,
        model: str | None = None,
    ) -> dict:
        return self._require_client().upload_document(
            thread_id, filename, data, self._resolve_model(model)
        )

    def select_urls(
        self, thread_id: str, urls: str | Iterable[str], model: str | None = None
    ):
        """Submit paper URLs to the existing paper-selection resume flow."""
        if isinstance(urls, str):
            selected_urls = [urls.strip()] if urls.strip() else []
        else:
            selected_urls = [str(url).strip() for url in urls if str(url).strip()]
        if not selected_urls:
            raise ValueError("At least one paper URL is required.")
        selection = "Select the papers matching these URLs: " + ", ".join(
            selected_urls
        )
        return self.resume(thread_id, selection, model)
