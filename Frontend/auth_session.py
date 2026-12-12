import streamlit as st


class AuthSession:
    """Manage Streamlit authentication state, separate from user actions."""

    _INITIAL_STATE = {
        "authenticated": False,
        "token": None,
        "user": None,
        "auth_mode": "Log in",
    }
    _SESSION_KEYS = (
        "authenticated", "token", "user", "messages", "thread_id",
        "awaiting_paper_selection", "workflow_running", "workflow_paused",
        "staged_files", "rejected_papers", "active_node", "node_trail",
    )

    @classmethod
    def initialize(cls) -> None:
        for key, value in cls._INITIAL_STATE.items():
            if key not in st.session_state:
                st.session_state[key] = value

    @staticmethod
    def is_authenticated() -> bool:
        return bool(
            st.session_state.get("authenticated")
            and st.session_state.get("token")
        )

    @staticmethod
    def set_authenticated(token: str, user: dict) -> None:
        st.session_state.token = token
        st.session_state.user = user or {}
        st.session_state.authenticated = True

    @classmethod
    def clear(cls) -> None:
        """Clear authentication and conversation state for this UI session."""
        for key in cls._SESSION_KEYS:
            st.session_state.pop(key, None)
        try:
            st.query_params.clear()
        except Exception:
            pass
