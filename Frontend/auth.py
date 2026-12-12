
"""Streamlit authentication screens for Researchly."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import re
import streamlit as st
from Frontend.auth_session import AuthSession
from Frontend.research_user import ResearchUser

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LEN = 8


# ----------------------------------------------------------
# Internals
# ----------------------------------------------------------

def _valid_email(value: str) -> bool:
    return bool(EMAIL_RE.match((value or "").strip()))


def _show_error(message: str) -> None:
    st.error(message or "Something went wrong. Please try again.")


# ----------------------------------------------------------
# Forms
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
# Public entry points and form handlers
# ----------------------------------------------------------

def _as_user(client_or_user) -> ResearchUser:
    if isinstance(client_or_user, ResearchUser):
        return client_or_user
    return ResearchUser(client=client_or_user)


def _render_login_form(user: ResearchUser) -> None:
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
            result = user.login(email, password)
        except Exception as exc:
            _show_error(str(exc))
            return

    if result and result.get("token"):
        st.rerun()
    else:
        _show_error(
            (result or {}).get("error")
            or "Invalid email or password."
        )


def _render_signup_form(user: ResearchUser) -> None:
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
            result = user.signup(email, password, name or None)
        except Exception as exc:
            _show_error(str(exc))
            return

    if result and result.get("token"):
        st.rerun()
    else:
        _show_error(
            (result or {}).get("error")
            or "Could not create account."
        )


def render_auth(client) -> bool:
    user = _as_user(client)
    AuthSession.initialize()

    page = st.query_params.get("auth_page")
    if page == "signup":
        st.session_state.auth_mode = "Sign up"
        st.query_params.clear()
    elif page == "login":
        st.session_state.auth_mode = "Log in"
        st.query_params.clear()

    st.markdown(AUTH_CSS, unsafe_allow_html=True)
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
            _render_login_form(user)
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
            _render_signup_form(user)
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

    return AuthSession.is_authenticated()


def render_logout_sidebar(user=None) -> None:
    user = _as_user(user)
    label = user.email or user.name or ""

    if label:
        st.caption(f"Signed in as **{label}**")

    if st.button("Log out", use_container_width=True):
        user.logout()
        st.rerun()
