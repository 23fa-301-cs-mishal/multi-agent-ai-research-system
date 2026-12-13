from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from Frontend.streamlit_client import ResearchlyClient


class ResearchUser:
    """Represent a user and expose their research actions."""

    DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"

    def __init__(
        self,
        client: ResearchlyClient,
        id: int | None = None,
        email: str | None = None,
        name: str | None = None,
        created_at: str | None = None,
        selected_model: str | None = None,
    ):
        if client is None:
            raise ValueError("An API client is required for research actions.")
        self.__client: ResearchlyClient = client
        self.__id = id
        self.__email = email
        self.__name = name
        self.__created_at = created_at
        self.__selected_model = selected_model or self.DEFAULT_MODEL

    @classmethod
    def from_dict(
        cls,
        user: dict | None,
        client: ResearchlyClient,
        selected_model: str | None = None,
    ) -> "ResearchUser":
        if user is not None and not isinstance(user, dict):
            raise TypeError("user must be a dictionary or None")
        user = user or {}
        return cls(
            client=client,
            id=user.get("id"),
            email=user.get("email"),
            name=user.get("name"),
            created_at=user.get("created_at"),
            selected_model=selected_model,
        )

    @property
    def id(self) -> int | None:
        return self.__id

    @property
    def email(self) -> str | None:
        return self.__email

    @property
    def name(self) -> str | None:
        return self.__name

    @property
    def created_at(self) -> str | None:
        return self.__created_at

    def get_user(self) -> dict:
        return {
            "id": self.__id,
            "email": self.__email,
            "name": self.__name,
            "created_at": self.__created_at,
        }

    def set_user(self, user: dict | None) -> None:
        if user is not None and not isinstance(user, dict):
            raise TypeError("user must be a dictionary or None")
        user = user or {}
        self.__id = user.get("id")
        self.__email = user.get("email")
        self.__name = user.get("name")
        self.__created_at = user.get("created_at")

    @property
    def selected_model(self) -> str:
        return self.__selected_model

    @selected_model.setter
    def selected_model(self, model: str) -> None:
        self.select_model(model)

    def __resolve_model(self, model: str | None = None) -> str:
        return model or self.__selected_model

    def query(
        self,
        thread_id: str,
        question: str,
        model: str | None = None,
    ):
        return self.__client.stream_chat(
            thread_id, question, self.__resolve_model(model)
        )

    def download_report(
        self,
        thread_id: str,
        file_format: str = "md",
        model: str | None = None,
        report_content: str | None = None,
    ):
        return self.__client.export_report(
            thread_id,
            self.__resolve_model(model),
            file_format,
            report_content=report_content,
        )

    def workflow_status(
        self, thread_id: str, model: str | None = None
    ) -> dict:
        return self.__client.workflow_status(
            thread_id, self.__resolve_model(model)
        )

    def pause(self, thread_id: str):
        return self.__client.pause(thread_id)

    def resume(
        self,
        thread_id: str,
        resume_value: Any = True,
        model: str | None = None,
    ):
        return self.__client.stream_resume(
            thread_id, self.__resolve_model(model), resume_value
        )

    def select_model(self, model: str) -> str:
        model = (model or "").strip()
        if not model:
            raise ValueError("A model must be selected.")
        self.__selected_model = model
        return model

    def upload_document(
        self,
        thread_id: str,
        filename: str,
        data: bytes,
        model: str | None = None,
    ) -> dict:
        return self.__client.upload_document(
            thread_id, filename, data, self.__resolve_model(model)
        )

    def select_urls(
        self,
        thread_id: str,
        urls: str | Iterable[str],
        model: str | None = None,
    ):
        if isinstance(urls, str):
            selected_urls = [urls.strip()] if urls.strip() else []
        else:
            selected_urls = [
                str(url).strip() for url in urls if str(url).strip()
            ]
        if not selected_urls:
            raise ValueError("At least one paper URL is required.")
        selection = "Select the papers matching these URLs: " + ", ".join(
            selected_urls
        )
        return self.resume(thread_id, selection, model)
