import json
import re
import sys
import time
import uuid
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from Frontend.auth import render_auth, render_logout_sidebar
from Frontend.auth_service import FrontendAuthService
from Frontend.research_user import ResearchUser
from Frontend.streamlit_client import AuthExpired, ResearchlyClient

st.set_page_config(
    page_title="Researchly",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

SLATE_CSS = """
<style>
    /* Main background */
    .stApp {
        background: #f4f8f6;
        color: #263b33;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #e8f0ec;
        border-right: 1px solid #d1dfd7;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* General text */
    html, body, [class*="css"],
    .stMarkdown, .stMarkdown p,
    .stMarkdown li, label,
    [data-testid="stWidgetLabel"] {
        color: #263b33;
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI",
                     Roboto, Helvetica, Arial, sans-serif;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        color: #263b33 !important;
    }

    /* Chat messages */
    div[data-testid="stChatMessage"] {
        background: #ffffff;
        border: 1px solid #dce7e1;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }

    div[data-testid="stChatMessage"] p,
    div[data-testid="stChatMessage"] li {
        color: #30443b;
        line-height: 1.65;
    }

    /* General buttons */
    .stButton > button {
        background: #e5eee9;
        color: #294438 !important;
        border: 1px solid #c9d9cf;
        border-radius: 10px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background: #d7e7dd;
        border-color: #9fbea9;
        color: #203d30 !important;
    }

    /* Pause button */
    section[data-testid="stSidebar"]
    div[data-testid="stHorizontalBlock"] > div:nth-child(1)
    .stButton > button {
        background: #dcebe2;
        color: #315d46 !important;
        border: 1px solid #b5d0bf;
    }

    section[data-testid="stSidebar"]
    div[data-testid="stHorizontalBlock"] > div:nth-child(1)
    .stButton > button:hover {
        background: #c9dfd1;
        color: #244a35 !important;
    }

    /* Resume button */
    section[data-testid="stSidebar"]
    div[data-testid="stHorizontalBlock"] > div:nth-child(2)
    .stButton > button {
        background: #43866a;
        color: #ffffff !important;
        border: 1px solid #367456;
    }

    section[data-testid="stSidebar"]
    div[data-testid="stHorizontalBlock"] > div:nth-child(2)
    .stButton > button:hover {
        background: #347456;
        color: #ffffff !important;
    }

    /* Text input and dropdowns */
    div[data-testid="stTextArea"] textarea,
    div[data-testid="stTextInput"] input,
    div[data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 1px solid #cbdad1 !important;
        color: #263b33 !important;
        border-radius: 12px !important;
    }

    div[data-testid="stTextArea"] textarea::placeholder,
    div[data-testid="stTextInput"] input::placeholder {
        color: #82938a !important;
    }

    /* Remove the black outer chat input container */
    div[data-testid="stBottom"] {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Remove background from the outer wrapper */
    div[data-testid="stBottom"] > div {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Remove background from the bottom block container */
    div[data-testid="stBottomBlockContainer"] {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Remove background from its inner wrapper */
    div[data-testid="stBottomBlockContainer"] > div {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Remove pseudo-element backgrounds */
    div[data-testid="stBottom"]::before,
    div[data-testid="stBottom"]::after,
    div[data-testid="stBottomBlockContainer"]::before,
    div[data-testid="stBottomBlockContainer"]::after {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Keep the actual chat text box unchanged */
    div[data-testid="stChatInput"] {
        background: #ffffff;
        border: 1px solid #cbdad1;
        border-radius: 14px;
    }

    div[data-testid="stChatInput"] textarea {
        color: #ffffff !important;
    }

    div[data-testid="stChatInput"] textarea::placeholder {
        color: #82938a !important;
    }

    /* Expanders */
    details {
        background: #edf4f0;
        border: 1px solid #d4e1d9;
        border-radius: 10px;
        padding: 10px 14px;
        margin-top: 12px;
    }

    details summary {
        cursor: pointer;
        color: #36775c;
        font-weight: 600;
        font-size: 0.9rem;
        list-style: none;
    }

    details summary::-webkit-details-marker {
        display: none;
    }

    /* Status indicators */
    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background: #edf3ef;
        border: 1px solid #d3dfd7;
        color: #52675b;
        font-size: 0.75rem;
    }

    .status-pill.ok {
        color: #24734e;
        border-color: #91bda2;
        background: #e4f2e9;
    }

    .status-pill.warn {
        color: #95651e;
        border-color: #e2c58c;
        background: #fbf3e3;
    }

    .status-pill.run {
        color: #326e91;
        border-color: #a8c9dd;
        background: #e9f3f8;
    }

    /* Agent spinner */
    .agent-spinner {
        display: inline-block;
        width: 12px;
        height: 12px;
        border: 2px solid #cbdad1;
        border-top-color: #43866a;
        border-radius: 50%;
        animation: spin 0.9s linear infinite;
        margin-right: 6px;
        vertical-align: middle;
    }

    @keyframes spin {
        100% { transform: rotate(360deg); }
    }

    /* File chips */
    .file-chip {
        display: inline-flex;
        align-items: center;
        background: #e5eee9;
        color: #294438;
        border: 1px solid #c9d9cf;
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 0.82rem;
        margin: 4px 8px 4px 0;
    }

    /* Download buttons */
    .stDownloadButton > button {
        background: #43866a;
        color: #ffffff !important;
        border: 1px solid #367456;
        border-radius: 10px;
    }

    .stDownloadButton > button:hover {
        background: #347456;
        color: #ffffff !important;
    }

    /* File uploader */
    div[data-testid="stFileUploader"] {
        background: transparent;
        border: none;
    }

    /* Alerts */
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Footer */
    footer {
        visibility: hidden;
    }

    #MainMenu {
        visibility: hidden;
    }
</style>
"""

st.markdown(SLATE_CSS, unsafe_allow_html=True)


# =========================================================
# AUTHENTICATION
# =========================================================

auth_service = FrontendAuthService.from_streamlit()
auth_service.initialize_session()

if not auth_service.is_authenticated():
    auth_notice = st.session_state.pop("auth_notice", None)
    if auth_notice:
        st.warning(auth_notice)
    render_auth(auth_service)
    st.stop()

client = auth_service.client
session_user = st.session_state.get("user") or {}
current_user = ResearchUser.from_dict(
    session_user,
    client,
    selected_model=st.session_state.get("model"),
)


# =========================================================
# HELPERS — must be defined BEFORE any usage
# =========================================================

MARKER_RE = re.compile(r"\n*<!--RETRIEVAL_JSON:([\s\S]*?)-->\s*$")


def split_retrieval_marker(content):
    if not isinstance(content, str):
        return content, None

    match = MARKER_RE.search(content)
    if not match:
        return content, None

    text = content[: match.start()].rstrip()

    try:
        details = json.loads(match.group(1))
    except Exception:
        details = None

    return text, details


def load_history(thread_id):
    msgs = client.get_history(thread_id)
    out = []

    for m in msgs:
        text, details = split_retrieval_marker(m.get("content", ""))
        out.append({
            "role": m.get("role", "assistant"),
            "content": text,
            "details": details,
            "report_content": m.get("report_content"),
        })

    return out


def add_message(role, content, details=None, report_content=None):
    st.session_state.messages.append({
        "role": role,
        "content": content,
        "details": details,
        "report_content": report_content,
    })


def begin_workflow():
    st.session_state.workflow_running = True
    st.session_state.workflow_paused = False


def begin_resume():
    st.session_state.workflow_running = True
    st.session_state.workflow_paused = False
    st.session_state._resume_was_paused = True
    st.session_state.resume_requested = True


def render_retrieval_details(details):
    if not details or not details.get("papers"):
        return

    total_chunks = sum(
        len(p.get("chunks") or []) for p in details["papers"]
    )

    with st.expander(
        f"▼ Retrieval details — {total_chunks} chunk(s) from "
        f"{len(details['papers'])} paper(s)"
    ):
        if details.get("query"):
            st.markdown(f"_Original query:_ `{details['query']}`")

        if (
            details.get("retrieval_query")
            and details["retrieval_query"] != details.get("query")
        ):
            st.markdown(
                f"_Expanded query:_ `{details['retrieval_query']}`"
            )

        if details.get("retrieval_mode"):
            st.markdown(f"_Mode:_ `{details['retrieval_mode']}`")

        st.divider()

        for idx, paper in enumerate(details["papers"], start=1):
            st.markdown(
                f"**{idx}. {paper.get('title') or 'Untitled'}**"
            )

            meta_parts = []

            if paper.get("year"):
                meta_parts.append(f"Year: {paper['year']}")

            if paper.get("openalex_relevance") is not None:
                try:
                    meta_parts.append(
                        f"OpenAlex: "
                        f"{float(paper['openalex_relevance']):.4f}"
                    )
                except (TypeError, ValueError):
                    pass

            if paper.get("chunks"):
                meta_parts.append(
                    f"{len(paper['chunks'])} chunk(s)"
                )

            if meta_parts:
                st.markdown(" · ".join(meta_parts))

            if paper.get("source_url"):
                st.markdown(f"URL: {paper['source_url']}")

            if paper.get("doi"):
                st.markdown(f"DOI: {paper['doi']}")

            for cidx, chunk in enumerate(
                paper.get("chunks") or [], start=1
            ):
                content = chunk.get("content", "") or ""
                scores = []

                if chunk.get("raw_score") is not None:
                    try:
                        scores.append(
                            f"raw {float(chunk['raw_score']):.4f}"
                        )
                    except (TypeError, ValueError):
                        pass

                if chunk.get("normalized_score") is not None:
                    try:
                        scores.append(
                            f"normalized "
                            f"{float(chunk['normalized_score']):.4f}"
                        )
                    except (TypeError, ValueError):
                        pass

                head = f"**Chunk {cidx}**"

                if scores:
                    head += " — " + " · ".join(scores)

                st.markdown(head)

                st.markdown(
                    f"> {content[:2000]}"
                    + ("..." if len(content) > 2000 else "")
                )

            st.divider()


def render_report_download_dropdown(key_suffix, report_content):
    state_key = f"report_dl_choice_{key_suffix}"

    if state_key not in st.session_state:
        st.session_state[state_key] = "None"

    choice = st.selectbox(
        "Download research report as",
        options=["None", "Markdown (.md)", "LaTeX (.tex)"],
        key=state_key,
        label_visibility="collapsed",
    )

    if choice == "None":
        return

    fmt = "md" if "Markdown" in choice else "latex"

    with st.spinner("Preparing report download..."):
        result = current_user.download_report(
            st.session_state.thread_id,
            fmt,
            model=st.session_state.model,
            report_content=report_content,
        )

    if not result:
        st.error("No research report is available in this conversation.")
        st.session_state[state_key] = "None"
        return

    data, fname = result
    st.download_button(
        label=f"Save {fname}",
        data=data,
        file_name=fname,
        mime="text/plain",
        key=f"save_report_{key_suffix}",
    )
    st.session_state[state_key] = "None"


def render_chat():
    for i, msg in enumerate(st.session_state.messages):
        role = msg["role"]

        with st.chat_message(
            role,
            avatar="🧑" if role == "user" else "🤖",
        ):
            st.markdown(msg["content"])

            if msg.get("details"):
                render_retrieval_details(msg["details"])

            if role == "assistant" and msg.get("content", "").strip():
                if msg.get("report_content"):
                    render_report_download_dropdown(
                        f"msg_{i}", msg["report_content"]
                    )


def _format_node_extra(node_update):
    """Format the extra info shown after a node name in the progress pill."""
    extra = ""

    if not isinstance(node_update, dict):
        return extra

    if "revision_count" in node_update:
        extra += f" · rev {node_update['revision_count']}"

    if node_update.get("critic_quality_score") is not None:
        try:
            extra += (
                f" · score "
                f"{float(node_update['critic_quality_score']):.2f}"
            )
        except (TypeError, ValueError):
            pass

    fb = node_update.get("critic_feedback")
    if isinstance(fb, list):
        extra += f" · {len(fb)} issue(s)"

    return extra


def _render_node_pill(node_ph, node, node_update, trail=None):
    extra = _format_node_extra(node_update)
    trail_html = (
        f" &nbsp;·&nbsp; {trail}" if trail else ""
    )
    node_ph.markdown(
        f"<span class='status-pill run'>"
        f"<span class='agent-spinner'></span>"
        f"<b>{node}</b>{extra}{trail_html}</span>",
        unsafe_allow_html=True,
    )


# =========================================================
# SESSION STATE
# =========================================================

if "thread" in st.query_params:
    st.session_state.thread_id = st.query_params["thread"]
else:
    st.session_state.thread_id = str(uuid.uuid4())
    st.query_params["thread"] = st.session_state.thread_id


defaults = {
    "messages": [],
    "awaiting_paper_selection": False,
    "workflow_running": False,
    "workflow_paused": False,
    "model": "nvidia/nemotron-3.5-super-vl:free",
    "staged_files": [],
    "rejected_papers": [],
    "active_node": "",
    "node_trail": [],
}

for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# =========================================================
# AUTHENTICATED PAGE
# =========================================================

try:

    # Reload history and workflow controls after a browser refresh or thread switch.
    if not st.session_state.messages and st.session_state.thread_id:
        history = load_history(st.session_state.thread_id)
        if history:
            st.session_state.messages = history

    # Always sync from the backend so refresh / restart / thread switch
    # restores the true pending state for this thread.
    thread_id = st.session_state.thread_id
    status = current_user.workflow_status(
        thread_id,
        model=st.session_state.model,
    )
    if not status.get("error"):
        st.session_state.workflow_paused = bool(status.get("paused"))
        st.session_state.awaiting_paper_selection = bool(
            status.get("awaiting_paper_selection")
        )
        if (
            st.session_state.workflow_paused
            or st.session_state.awaiting_paper_selection
        ):
            st.session_state.workflow_running = False
        elif status.get("active"):
            st.session_state.workflow_running = True

        # The pause notice is persisted with the conversation. Use it as a
        # recovery signal if the saved graph snapshot lacks its interrupt
        # payload, but never replace a run the backend reports as active.
        latest_assistant_text = next(
            (
                str(message.get("content") or "")
                for message in reversed(st.session_state.messages)
                if message.get("role") == "assistant"
            ),
            "",
        )
        if (
            not status.get("active")
            and not st.session_state.awaiting_paper_selection
            and "Click Resume to continue" in latest_assistant_text
        ):
            st.session_state.workflow_paused = True
            st.session_state.workflow_running = False


    # =========================================================
    # SIDEBAR
    # =========================================================

    with st.sidebar:
        st.markdown("### 📚 Researchly")

        if st.button("➕ New chat", use_container_width=True):
            new_id = str(uuid.uuid4())

            st.session_state.thread_id = new_id
            st.query_params["thread"] = new_id
            st.session_state.messages = []
            st.session_state.awaiting_paper_selection = False
            st.session_state.workflow_running = False
            st.session_state.workflow_paused = False
            st.session_state.staged_files = []
            st.session_state.rejected_papers = []

            st.rerun()

        st.divider()
        st.markdown("**Model**")

        model_options = [
            "nvidia/nemotron-3.5-super-vl:free",
            "nvidia/nemotron-3.5-lightning:free",
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "particle-ai/particle-1:free",
            "baidu/ernie-5.5-flash-preview:free",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "recursive/flint-v1.0:free",
            "google/gemma-4-26b-a4b-it:free",
            "google/gemma-4-31b-it:free",
        ]

        current = st.session_state.model
        idx = model_options.index(current) if current in model_options else 0

        selected_model = st.selectbox(
            "Model",
            options=model_options,
            index=idx,
            label_visibility="collapsed",
        )
        st.session_state.model = current_user.select_model(selected_model)

        c_pause, c_resume = st.columns(2)

        with c_pause:
            if st.button(
                "Pause",
                use_container_width=True,
                disabled=not (
                    st.session_state.workflow_running
                    and not st.session_state.workflow_paused
                ),
            ):
                pause_result = current_user.pause(st.session_state.thread_id)
                if not pause_result.get("success"):
                    st.error(
                        pause_result.get("message", "Could not pause workflow.")
                    )
                else:
                    deadline = time.monotonic() + 620
                    with st.spinner(
                        "Waiting for the current agent step to finish..."
                    ):
                        while time.monotonic() < deadline:
                            status = current_user.workflow_status(
                                st.session_state.thread_id,
                                model=st.session_state.model,
                            )
                            if status.get("error"):
                                st.error(status["error"])
                                break
                            if status.get("paused") and not status.get("active"):
                                st.session_state.workflow_paused = True
                                st.session_state.workflow_running = False
                                st.session_state.messages = load_history(
                                    st.session_state.thread_id
                                )
                                st.info("Workflow paused. Click Resume to continue.")
                                break
                            if status.get("awaiting_paper_selection"):
                                st.session_state.awaiting_paper_selection = True
                                st.session_state.workflow_running = False
                                st.session_state.messages = load_history(
                                    st.session_state.thread_id
                                )
                                break
                            if not status.get("active"):
                                st.session_state.workflow_running = False
                                st.session_state.messages = load_history(
                                    st.session_state.thread_id
                                )
                                st.info(
                                    "The workflow finished before it reached "
                                    "the pause checkpoint."
                                )
                                break
                            time.sleep(0.5)
                        else:
                            st.warning(
                                "The current agent step is still running. "
                                "The pause request will take effect at its "
                                "next checkpoint."
                            )

        with c_resume:
            st.button(
                "Resume",
                use_container_width=True,
                disabled=not st.session_state.workflow_paused,
                on_click=begin_resume,
            )
            if st.session_state.pop("resume_requested", False):
                paused_now = bool(
                    st.session_state.pop("_resume_was_paused", False)
                )
                awaiting_now = False
                with st.chat_message("assistant", avatar="\U0001F916"):
                    status_ph = st.empty()
                    node_ph = st.empty()
                    content_ph = st.empty()

                    buffer = ""
                    details_payload = None
                    report_content_payload = None
                    error_text = None

                    status_ph.markdown(
                        f"<span class='status-pill run'>"
                        f"<span class='agent-spinner'></span>Resuming...</span>",
                        unsafe_allow_html=True,
                    )

                    for event in current_user.resume(
                        st.session_state.thread_id,
                        resume_value=True,
                        model=st.session_state.model,
                    ):
                        if not isinstance(event, dict):
                            continue

                        if event.get("node_event"):
                            ne = event["node_event"]
                            node = ne.get("node") or ""
                            _render_node_pill(node_ph, node, ne)

                        if event.get("status") == "paused":
                            paused_now = True
                            buffer = event.get("message", "") or buffer
                            break

                        if event.get("status") == "awaiting_paper_selection":
                            awaiting_now = True
                            paused_now = False
                            buffer = event.get("message", "") or buffer
                            break

                        tok = event.get("token")
                        if tok is not None:
                            buffer += tok
                            content_ph.markdown(buffer)

                        if event.get("retrieval_details"):
                            details_payload = event["retrieval_details"]

                        if event.get("report_content"):
                            report_content_payload = event["report_content"]

                        if event.get("error"):
                            error_text = event["error"]
                            break

                        if event.get("done"):
                            break

                    status_ph.empty()
                    node_ph.empty()

                    if error_text:
                        content_ph.error(f"Error: {error_text}")
                        add_message("assistant", f"Error: {error_text}")
                        current_status = current_user.workflow_status(
                            st.session_state.thread_id,
                            model=st.session_state.model,
                        )
                        if not current_status.get("error"):
                            paused_now = bool(current_status.get("paused"))
                            st.session_state.awaiting_paper_selection = bool(
                                current_status.get("awaiting_paper_selection")
                            )
                            st.session_state.workflow_running = bool(
                                current_status.get("active")
                            )
                    else:
                        if buffer:
                            content_ph.markdown(buffer)
                        add_message(
                            "assistant",
                            buffer or "Resumed.",
                            details_payload,
                            report_content_payload,
                        )
                        if details_payload:
                            render_retrieval_details(details_payload)

                st.session_state.workflow_paused = paused_now
                if not error_text:
                    st.session_state.awaiting_paper_selection = awaiting_now
                    st.session_state.workflow_running = False
                st.session_state.active_node = ""
                st.rerun()

        if st.session_state.awaiting_paper_selection:
            st.warning("Waiting for paper selection")

        st.divider()
        st.markdown("**Recent chats**")

        conversations = client.list_conversations()

        if not conversations:
            st.caption("No chats yet")
        else:
            for conv in conversations:
                title = (conv.get("title") or "New Chat")[:32]
                active = (
                    conv["thread_id"] == st.session_state.thread_id
                )
                label = f"▶ {title}" if active else title

                if st.button(
                    label,
                    key=f"conv_{conv['thread_id']}",
                    use_container_width=True,
                ):
                    if not active:
                        new_id = conv["thread_id"]

                        st.session_state.thread_id = new_id
                        st.query_params["thread"] = new_id
                        st.session_state.messages = load_history(new_id)
                        st.session_state.awaiting_paper_selection = False
                        st.session_state.workflow_running = False
                        st.session_state.workflow_paused = False
                        st.session_state.staged_files = []

                        st.rerun()

        # =====================================================
        # LOGOUT
        # =====================================================

        st.divider()
        render_logout_sidebar(auth_service, current_user)


    # =========================================================
    # TOPBAR
    # =========================================================

    status_class = "ok"
    status_text = "Ready"

    if (
        st.session_state.workflow_running
        and not st.session_state.workflow_paused
    ):
        status_class = "run"
        status_text = (
            f"Working · {st.session_state.active_node or 'starting...'}"
        )

    elif st.session_state.workflow_paused:
        status_class = "warn"
        status_text = "Paused"

    elif st.session_state.awaiting_paper_selection:
        status_class = "warn"
        status_text = "Waiting for paper selection"


    st.markdown(
        f"<div style='display:flex;justify-content:space-between;"
        f"align-items:center;padding-bottom:8px;"
        f"border-bottom:1px solid #d1dfd7;margin-bottom:14px;'>"
        f"<div style='font-weight:700;font-size:1.15rem;color:#263b33;'>"
        f"Researchly</div>"
        f"<div><span class='status-pill {status_class}'>"
        f"{status_text}</span></div></div>",
        unsafe_allow_html=True,
    )


    # =========================================================
    # WELCOME + CHAT
    # =========================================================

    if not st.session_state.messages:
        st.markdown(
            "<div style='text-align:center;padding:60px 20px 20px;'>"
            "<h1 style='color:#263b33;'>How can I help you today?</h1>"
            "<p style='color:#63766c;'>Ask questions, upload documents, "
            "and research academic literature.</p></div>",
            unsafe_allow_html=True,
        )


    render_chat()


    if st.session_state.rejected_papers:
        with st.expander(
            f"▼ Full paper pool from last search "
            f"({len(st.session_state.rejected_papers)} not selected)"
        ):
            for i, p in enumerate(
                st.session_state.rejected_papers, start=1
            ):
                md = p.get("metadata") or p

                st.markdown(
                    f"**{i}. {md.get('title') or 'Untitled'}** — "
                    f"{md.get('year') or 'n/a'}"
                )


    # =========================================================
    # INPUT
    # =========================================================

    if st.session_state.staged_files:
        rm_cols = st.columns(
            min(len(st.session_state.staged_files), 4)
        )

        for i, f in enumerate(
            list(st.session_state.staged_files)
        ):
            with rm_cols[i % 4]:
                if st.button(
                    f"✕ {f['name']}",
                    key=f"rm_staged_{i}",
                    use_container_width=True,
                ):
                    st.session_state.staged_files.pop(i)
                    st.rerun()


    placeholder = (
        "Type your paper selection or a question..."
        if st.session_state.awaiting_paper_selection
        else "Ask anything..."
    )


    chat_input_value = st.chat_input(
        placeholder,
        accept_file="multiple",
        file_type=["pdf", "docx", "txt", "md", "py", "csv"],
        on_submit=begin_workflow,
    )


    prompt = None

    if chat_input_value:
        prompt = chat_input_value.text or ""
        picked_files = chat_input_value.files or []

        if picked_files:
            existing_names = {
                f["name"] for f in st.session_state.staged_files
            }

            for uf in picked_files:
                if uf.name not in existing_names:
                    st.session_state.staged_files.append({
                        "name": uf.name,
                        "bytes": uf.getvalue(),
                    })

                    existing_names.add(uf.name)


    # =========================================================
    # SEND
    # =========================================================

    if prompt or st.session_state.staged_files:

        if st.session_state.staged_files:
            upload_lines = []

            for f in st.session_state.staged_files:
                with st.spinner(f"Uploading {f['name']}..."):
                    res = current_user.upload_document(
                        st.session_state.thread_id,
                        f["name"],
                        f["bytes"],
                        model=st.session_state.model,
                    )

                if res.get("success"):
                    upload_lines.append(
                        f"✅ {f['name']} ({res.get('chunks', 0)} chunks)"
                    )
                else:
                    upload_lines.append(
                        f"❌ {f['name']} — "
                        f"{res.get('message', 'failed')}"
                    )

            add_message("user", "📎 Uploaded file(s)")

            add_message(
                "assistant",
                "**Upload summary**\n\n" + "\n".join(upload_lines),
            )

            st.session_state.staged_files = []

            if not prompt:
                prompt = "Summarize the documents I just uploaded."

        if prompt:
            add_message("user", prompt)

            with st.chat_message("user", avatar="🧑"):
                st.markdown(prompt)

            # -------- Paper selection resume (streaming) --------
            if st.session_state.awaiting_paper_selection:
                st.session_state.awaiting_paper_selection = False
                st.session_state.workflow_running = True
                st.session_state.node_trail = []

                with st.chat_message("assistant", avatar="\U0001F916"):
                    status_ph = st.empty()
                    node_ph = st.empty()
                    content_ph = st.empty()

                    buffer = ""
                    details_payload = None
                    report_content_payload = None
                    error_text = None
                    awaiting_now = False
                    paused_now = False

                    status_ph.markdown(
                        f"<span class='status-pill run'>"
                        f"<span class='agent-spinner'></span>"
                        f"Processing paper selection…</span>",
                        unsafe_allow_html=True,
                    )

                    selected_urls = [
                        url.rstrip(".,;:!?)]}")
                        for url in re.findall(r"https?://[^\s,]+", prompt)
                    ]
                    resume_events = (
                        current_user.select_urls(
                            st.session_state.thread_id,
                            selected_urls,
                            model=st.session_state.model,
                        )
                        if selected_urls
                        else current_user.resume(
                            st.session_state.thread_id,
                            resume_value=prompt,
                            model=st.session_state.model,
                        )
                    )
                    for event in resume_events:
                        if not isinstance(event, dict):
                            continue

                        if event.get("node_event"):
                            ne = event["node_event"]
                            node = ne.get("node") or ""

                            st.session_state.active_node = node
                            st.session_state.node_trail.append(node)

                            trail = " → ".join(
                                st.session_state.node_trail[-6:]
                            )

                            _render_node_pill(
                                node_ph, node, ne, trail=trail
                            )

                        if event.get("status") == "awaiting_paper_selection":
                            awaiting_now = True
                            buffer = event.get("message", "") or buffer
                            break

                        if event.get("status") == "paused":
                            paused_now = True
                            buffer = event.get("message", "") or buffer
                            break

                        tok = event.get("token")
                        if tok is not None:
                            buffer += tok
                            content_ph.markdown(buffer)

                        if event.get("retrieval_details"):
                            details_payload = event["retrieval_details"]

                        if event.get("report_content"):
                            report_content_payload = event["report_content"]

                        if event.get("error"):
                            error_text = event["error"]
                            break

                        if event.get("done"):
                            break

                    status_ph.empty()
                    node_ph.empty()

                    if error_text:
                        content_ph.error(f"Error: {error_text}")
                        add_message("assistant", f"Error: {error_text}")
                    else:
                        if buffer:
                            content_ph.markdown(buffer)
                        add_message(
                            "assistant",
                            buffer or "Done.",
                            details_payload,
                            report_content_payload,
                        )
                        if details_payload:
                            render_retrieval_details(details_payload)

                if awaiting_now:
                    st.session_state.awaiting_paper_selection = True

                if paused_now:
                    st.session_state.workflow_paused = True

                st.session_state.workflow_running = False
                st.session_state.active_node = ""
                st.rerun()

            # -------- Normal chat (streaming) --------
            st.session_state.workflow_running = True
            st.session_state.node_trail = []

            with st.chat_message("assistant", avatar="\U0001F916"):
                status_ph = st.empty()
                node_ph = st.empty()
                content_ph = st.empty()

                buffer = ""
                details_payload = None
                report_content_payload = None
                error_text = None
                awaiting_now = False
                paused_now = False

                status_ph.markdown(
                    f"<span class='status-pill run'>"
                    f"<span class='agent-spinner'></span>Working…</span>",
                    unsafe_allow_html=True,
                )

                for event in current_user.query(
                    st.session_state.thread_id,
                    prompt,
                    model=st.session_state.model,
                ):
                    if not isinstance(event, dict):
                        continue

                    if event.get("node_event"):
                        ne = event["node_event"]
                        node = ne.get("node") or ""

                        st.session_state.active_node = node
                        st.session_state.node_trail.append(node)

                        trail = " → ".join(
                            st.session_state.node_trail[-6:]
                        )

                        _render_node_pill(
                            node_ph, node, ne, trail=trail
                        )

                    if event.get("status") == "awaiting_paper_selection":
                        awaiting_now = True
                        buffer = event.get("message", "") or buffer
                        break

                    if event.get("status") == "paused":
                        paused_now = True
                        buffer = event.get("message", "") or buffer
                        break

                    tok = event.get("token")

                    if tok is not None:
                        buffer += tok
                        content_ph.markdown(buffer)

                    if event.get("retrieval_details"):
                        details_payload = event["retrieval_details"]

                    if event.get("report_content"):
                        report_content_payload = event["report_content"]

                    if event.get("rejected_papers"):
                        st.session_state.rejected_papers = (
                            event["rejected_papers"]
                        )

                    if event.get("error"):
                        error_text = event["error"]
                        break

                    if event.get("done"):
                        break

                status_ph.empty()
                node_ph.empty()

                if error_text:
                    content_ph.error(f"Error: {error_text}")
                    add_message(
                        "assistant",
                        f"Error: {error_text}",
                    )

                else:
                    if buffer:
                        content_ph.markdown(buffer)

                    add_message(
                        "assistant",
                        buffer or "Done.",
                        details_payload,
                        report_content_payload,
                    )

                    if details_payload:
                        render_retrieval_details(details_payload)

                if awaiting_now:
                    st.session_state.awaiting_paper_selection = True

                if paused_now:
                    st.session_state.workflow_paused = True

            st.session_state.workflow_running = False
            st.session_state.active_node = ""
            st.rerun()


except AuthExpired as error:
    auth_notice = error.get_message()
    auth_service.logout()
    st.session_state["auth_notice"] = auth_notice
    st.rerun()