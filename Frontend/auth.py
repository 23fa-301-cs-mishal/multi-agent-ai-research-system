
"""Streamlit login / signup screen for Researchly.

Wired from app.py like this:

    from auth import render_auth, init_auth_state, is_authenticated
    init_auth_state()
    if not is_authenticated():
        render_auth(client)
        st.stop()

The client passed in must implement:
    client.login(email, password) -> {"token": str, "user": {...}} | {"error": str}
    client.signup(email, password, name) -> same shape
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import re
from fastapi import HTTPException
from passlib.context import CryptContext
import streamlit as st
from abc import ABC, abstractmethod

from database.Database import Database
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LEN = 8


# ----------------------------------------------------------
# Session-state helpers
# ----------------------------------------------------------
class Auth(ABC):
    @staticmethod
    def init_auth_state() -> None:
        for key, value in {
            "authenticated": False,
            "token": None,
            "user": None,
            "auth_mode": "Log in",
        }.items():
            if key not in st.session_state:
                st.session_state[key] = value


    @staticmethod
    def public_user(user) -> dict:
        return {
            "id": user.id,
            "email": user.email,
            "name": user.name,
            "created_at": user.created_at.isoformat() if user.created_at else None,
        }
    @staticmethod
    def is_authenticated() -> bool:
        return bool(
            st.session_state.get("authenticated")
            and st.session_state.get("token")
        )
    # @staticmethod
    # def login(email:str,password:str):
    #     user = Database.get_user_by_email(email)
    #     if not user or not pwd_context.verify(password, user.password_hash):
    #         raise HTTPException(401, "Invalid email or password.")
    #     return {
    #         "token": create_access_token(user.id, user.email), # type: ignore
    #         "user": Auth.public_user(user),
    #     }
    @staticmethod
    def logout() -> None:
        """Wipe every auth- and conversation-related key, then clear the URL."""
        for key in (
            "authenticated", "token", "user",
            "messages", "thread_id",
            "awaiting_paper_selection", "workflow_running", "workflow_paused",
            "staged_files", "rejected_papers", "active_node", "node_trail",
        ):
            st.session_state.pop(key, None)

        try:
            st.query_params.clear()
        except Exception:
            pass


# ----------------------------------------------------------
# Internals
# ----------------------------------------------------------

def _apply_auth_result(result: dict) -> None:
    st.session_state.token = result["token"]
    st.session_state.user = result.get("user") or {}
    st.session_state.authenticated = True
    st.rerun()


def _valid_email(value: str) -> bool:
    return bool(EMAIL_RE.match((value or "").strip()))


def _show_error(message: str) -> None:
    st.error(message or "Something went wrong. Please try again.")


# ----------------------------------------------------------
# Forms
# ----------------------------------------------------------

def _login_form(client) -> None:
    with st.form("login_form", clear_on_submit=False):

        email = st.text_input(
            "Email",
            key="login_email",
            placeholder="you@example.com",
        )

        password = st.text_input(
            "Password",
            key="login_password",
            type="password",
            placeholder="Enter your password",
        )

        submitted = st.form_submit_button(
            "Log in",
            use_container_width=True,
            type="primary",
        )

    if not submitted:
        return

    email = (email or "").strip()
    password = password or ""

    if not email or not password:
        _show_error("Email and password are required.")
        return

    if not _valid_email(email):
        _show_error("Please enter a valid email address.")
        return

    with st.spinner("Signing in..."):
        try:
            result = client.login(email, password)
        except Exception as exc:
            _show_error(str(exc))
            return

    if result and result.get("token"):
        _apply_auth_result(result)
    else:
        _show_error(
            (result or {}).get("error")
            or "Invalid email or password."
        )


def _signup_form(client) -> None:
    with st.form("signup_form", clear_on_submit=False):

        name = st.text_input(
            "Name",
            key="signup_name",
            placeholder="Jane Doe",
        )

        email = st.text_input(
            "Email",
            key="signup_email",
            placeholder="you@example.com",
        )

        password = st.text_input(
            "Password",
            key="signup_password",
            type="password",
            help=f"At least {MIN_PASSWORD_LEN} characters.",
        )

        password2 = st.text_input(
            "Confirm password",
            key="signup_password2",
            type="password",
        )

        submitted = st.form_submit_button(
            "Create account",
            use_container_width=True,
            type="primary",
        )

    if not submitted:
        return

    name = (name or "").strip()
    email = (email or "").strip()
    password = password or ""
    password2 = password2 or ""

    if not email or not password:
        _show_error("Email and password are required.")
        return

    if not _valid_email(email):
        _show_error("Please enter a valid email address.")
        return

    if len(password) < MIN_PASSWORD_LEN:
        _show_error(
            f"Password must be at least {MIN_PASSWORD_LEN} characters."
        )
        return

    if password != password2:
        _show_error("Passwords do not match.")
        return

    with st.spinner("Creating account..."):
        try:
            result = client.signup(email, password, name or None)
        except Exception as exc:
            _show_error(str(exc))
            return

    if result and result.get("token"):
        _apply_auth_result(result)
    else:
        _show_error(
            (result or {}).get("error")
            or "Could not create account."
        )


# ----------------------------------------------------------
# Authentication page styling
# ----------------------------------------------------------

AUTH_CSS = """
<style>

/* Authentication card */
div[data-testid="stForm"] {
    background: #ffffff !important;
    border: 1px solid #dce7e1 !important;
    border-radius: 14px !important;
    padding: 25px !important;
}

/* Main login/signup button */
div[data-testid="stFormSubmitButton"] button {
    background: #43866a !important;
    color: #ffffff !important;
    border: 1px solid #367456 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    min-height: 42px !important;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: #347456 !important;
    color: #ffffff !important;
    border-color: #347456 !important;
}

/* Remove red focus outline and use Researchly green */
div[data-testid="stTextInput"] input {
    background: #ffffff !important;
    color: #263b33 !important;
    border: 1px solid #cbdad1 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}

div[data-testid="stTextInput"] input:focus {
    border: 1px solid #43866a !important;
    box-shadow: 0 0 0 1px #43866a !important;
}

/* Text link styling */
a.auth-link {
    color: #43866a !important;
    font-weight: 600 !important;
    text-decoration: none !important;
    cursor: pointer !important;
}

a.auth-link:hover {
    color: #347456 !important;
    text-decoration: underline !important;
}

/* Form labels */
div[data-testid="stTextInput"] label {
    color: #263b33 !important;
}

/* Hide unnecessary default decoration */
footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
"""


# ----------------------------------------------------------
# Public entry point
# ----------------------------------------------------------

def render_auth(client) -> bool:

    Auth.init_auth_state()

    # Handle navigation links
    page = st.query_params.get("auth_page")

    if page == "signup":
        st.session_state.auth_mode = "Sign up"
        st.query_params.clear()

    elif page == "login":
        st.session_state.auth_mode = "Log in"
        st.query_params.clear()

    st.markdown(AUTH_CSS, unsafe_allow_html=True)

    # Researchly heading
    st.markdown(
        """
        <div style="
            text-align:center;
            padding:45px 0 20px;
        ">
            <h1 style="
                color:#263b33;
                font-size:2.3rem;
                margin-bottom:5px;
            ">📚 Researchly</h1>

           
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, mid, _ = st.columns([1, 1.5, 1])

    with mid:

        if st.session_state.auth_mode == "Log in":

            st.markdown(
                """
                <div style="text-align:center;margin-bottom:22px;">
                    <h2 style="color:#263b33;">Welcome back</h2>
                    <p style="color:#63766c;">
                        Log in to continue to Researchly
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Only one button: Log in
            _login_form(client)

            # Clickable signup text link
            st.markdown(
                """
                <div style="
                    text-align:center;
                    margin-top:20px;
                    color:#63766c;
                    font-size:0.95rem;
                ">
                    Don't have an account?
                    <a class="auth-link" href="?auth_page=signup">
                        Sign up
                    </a>
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                """
                <div style="text-align:center;margin-bottom:22px;">
                    <h2 style="color:#263b33;">Create your account</h2>
                    <p style="color:#63766c;">
                        Sign up to get started with Researchly
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Only one button: Create account
            _signup_form(client)

            # Clickable login text link
            st.markdown(
                """
                <div style="
                    text-align:center;
                    margin-top:20px;
                    color:#63766c;
                    font-size:0.95rem;
                ">
                    Already have an account?
                    <a class="auth-link" href="?auth_page=login">
                        Log in
                    </a>
                </div>
                """,
                unsafe_allow_html=True,
            )

    return Auth.is_authenticated()


# ----------------------------------------------------------
# Logout sidebar
# ----------------------------------------------------------

def render_logout_sidebar() -> None:
    """Drop-in block for the sidebar."""

    user = st.session_state.get("user") or {}

    label = user.get("email") or user.get("name") or ""

    if label:
        st.caption(f"Signed in as **{label}**")

    if st.button("Log out", use_container_width=True):
        Auth.logout()
        st.rerun()
