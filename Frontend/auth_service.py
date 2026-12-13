from Frontend.streamlit_client import ResearchlyClient


class FrontendAuthService:
    """Manage frontend authentication requests, client tokens, and UI session state."""

    __INITIAL_STATE = {
        "authenticated": False,
        "token": None,
        "user": None,
        "auth_mode": "Log in",
    }
    __SESSION_KEYS = (
        "authenticated", "token", "user", "messages", "thread_id",
        "awaiting_paper_selection", "workflow_running", "workflow_paused",
        "staged_files", "rejected_papers", "active_node", "node_trail",
    )

    def __init__(
        self,
        client: ResearchlyClient | None = None,
        session_state=None,
        query_params=None,
    ):
        self.__session_state = session_state
        self.__query_params = query_params
        if client is None:
            token = (
                self.__session_state.get("token")
                if self.__session_state is not None
                else None
            )
            client = ResearchlyClient(token=token)
        self.__client = client

    @classmethod
    def from_streamlit(
        cls,
        client: ResearchlyClient | None = None,
    ) -> "FrontendAuthService":
        import streamlit as st

        return cls(
            client=client,
            session_state=st.session_state,
            query_params=st.query_params,
        )

    @property
    def client(self) -> ResearchlyClient:
        return self.__client

    def initialize_session(self) -> None:
        if self.__session_state is None:
            return
        for key, value in self.__INITIAL_STATE.items():
            if key not in self.__session_state:
                self.__session_state[key] = value

    def is_authenticated(self) -> bool:
        if self.__session_state is None:
            return False
        return bool(
            self.__session_state.get("authenticated")
            and self.__session_state.get("token")
        )

    def set_authenticated(self, token: str, user: dict | None = None) -> None:
        self.__client.set_token(token)
        if self.__session_state is not None:
            self.__session_state["token"] = token
            self.__session_state["user"] = user or {}
            self.__session_state["authenticated"] = True

    def login(self, email: str, password: str) -> dict:
        result = self.__client.login_request(email, password)
        if isinstance(result, dict) and result.get("token"):
            self.set_authenticated(result["token"], result.get("user") or {}) # type: ignore
        return result

    def signup(
        self,
        email: str,
        password: str,
        name: str | None = None,
    ) -> dict:
        result = self.__client.signup_request(email, password, name)
        if isinstance(result, dict) and result.get("token"):
            self.set_authenticated(result["token"], result.get("user") or {})# type: ignore
        return result

    def logout(self) -> None:
        self.__client.set_token(None)
        if self.__session_state is not None:
            for key in self.__SESSION_KEYS:
                self.__session_state.pop(key, None)
        if self.__query_params is not None:
            try:
                self.__query_params.clear()
            except Exception:
                pass
