import json
import re
import uuid

import streamlit as st

from streamlit_client import BappyClient


st.set_page_config(
    page_title="BappyGPT",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

SLATE_CSS = """
<style>
    .stApp { background: #1e2229; }
    section[data-testid="stSidebar"] {
        background: #181c22;
        border-right: 1px solid #2c313a;
    }
    header[data-testid="stHeader"] { background: transparent; }
    html, body, [class*="css"] {
        color: #e6e8eb;
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI",
                     Roboto, Helvetica, Arial, sans-serif;
    }
    div[data-testid="stChatMessage"] {
        background: #262b33; border: 1px solid #2c313a;
        border-radius: 14px; padding: 14px 16px; margin-bottom: 12px;
    }
    div[data-testid="stChatMessage"] p { color: #e6e8eb; line-height: 1.65; }

    .stButton > button {
        background: #2a3040; color: #e6e8eb;
        border: 1px solid #374050; border-radius: 10px;
        font-weight: 500;
    }
    .stButton > button:hover {
        background: #333a4a; border-color: #4a5468; color: #ffffff;
    }

    div[data-testid="stFileUploader"] {
        background: transparent; border: none; padding: 0;
    }
    div[data-testid="stFileUploader"] section { padding: 0; border: none; }
    div[data-testid="stFileUploader"] small,
    div[data-testid="stFileUploader"] label { display: none; }
    div[data-testid="stFileUploader"] button {
        background: #2a3040 !important;
        color: #e6e8eb !important;
        border: 1px solid #374050 !important;
        border-radius: 12px !important;
        width: 44px !important; height: 44px !important;
        padding: 0 !important; font-size: 0 !important;
    }
    div[data-testid="stFileUploader"] button::before {
        content: "📎"; font-size: 18px;
    }

    div[data-testid="stTextArea"] textarea,
    div[data-testid="stTextInput"] input,
    div[data-baseweb="select"] > div {
        background: #262b33 !important;
        border: 1px solid #374050 !important;
        color: #e6e8eb !important;
        border-radius: 12px !important;
    }

    details {
        background: #232830; border: 1px solid #2f3541;
        border-radius: 10px; padding: 10px 14px; margin-top: 12px;
    }
    details summary {
        cursor: pointer; color: #65b8ff; font-weight: 600;
        font-size: 0.9rem; list-style: none;
    }
    details summary::-webkit-details-marker { display: none; }

    .status-pill {
        display: inline-block; padding: 4px 10px;
        border-radius: 999px; background: #232830;
        border: 1px solid #2f3541; color: #9aa4b2;
        font-size: 0.75rem;
    }
    .status-pill.ok { color: #10a37f; border-color: #10a37f; }
    .status-pill.warn { color: #d97706; border-color: #d97706; }
    .status-pill.run { color: #65b8ff; border-color: #65b8ff; }

    .agent-spinner {
        display: inline-block;
        width: 12px; height: 12px;
        border: 2px solid #374050; border-top-color: #65b8ff;
        border-radius: 50%;
        animation: spin 0.9s linear infinite;
        margin-right: 6px; vertical-align: middle;
    }
    @keyframes spin { 100% { transform: rotate(360deg); } }

    .file-chip {
        display: inline-flex; align-items: center;
        background: #2a3040; color: #e6e8eb;
        border: 1px solid #374050;
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 0.82rem;
        margin: 4px 8px 4px 0;
    }

    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
</style>
"""
st.markdown(SLATE_CSS, unsafe_allow_html=True)


client = BappyClient()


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
        })
    return out


def add_message(role, content, details=None):
    st.session_state.messages.append({
        "role": role, "content": content, "details": details,
    })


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
            st.markdown(f"_Expanded query:_ `{details['retrieval_query']}`")
        if details.get("retrieval_mode"):
            st.markdown(f"_Mode:_ `{details['retrieval_mode']}`")
        st.divider()

        for idx, paper in enumerate(details["papers"], start=1):
            st.markdown(f"**{idx}. {paper.get('title') or 'Untitled'}**")
            meta_parts = []
            if paper.get("year"):
                meta_parts.append(f"Year: {paper['year']}")
            if paper.get("openalex_relevance") is not None:
                try:
                    meta_parts.append(
                        f"OpenAlex: {float(paper['openalex_relevance']):.4f}"
                    )
                except (TypeError, ValueError):
                    pass
            if paper.get("chunks"):
                meta_parts.append(f"{len(paper['chunks'])} chunk(s)")
            if meta_parts:
                st.markdown(" · ".join(meta_parts))
            if paper.get("source_url"):
                st.markdown(f"URL: {paper['source_url']}")
            if paper.get("doi"):
                st.markdown(f"DOI: {paper['doi']}")

            for cidx, chunk in enumerate(paper.get("chunks") or [], start=1):
                content = chunk.get("content", "") or ""
                scores = []
                if chunk.get("raw_score") is not None:
                    try:
                        scores.append(f"raw {float(chunk['raw_score']):.4f}")
                    except (TypeError, ValueError):
                        pass
                if chunk.get("normalized_score") is not None:
                    try:
                        scores.append(
                            f"normalized {float(chunk['normalized_score']):.4f}"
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


def render_download_dropdown(key_suffix):
    state_key = f"dl_choice_{key_suffix}"
    if state_key not in st.session_state:
        st.session_state[state_key] = "—"
    choice = st.selectbox(
        "Download conversation as",
        options=["—", "Markdown (.md)", "LaTeX (.tex)"],
        key=state_key,
        label_visibility="collapsed",
    )
    if choice == "—":
        return
    fmt = "md" if "Markdown" in choice else "latex"
    with st.spinner("Preparing download..."):
        result = client.export_conversation(
            st.session_state.thread_id, st.session_state.model, fmt
        )
    if not result:
        st.error("No conversation available to download.")
        st.session_state[state_key] = "—"
        return
    data, fname = result
    st.download_button(
        label=f"💾 Save {fname}",
        data=data, file_name=fname, mime="text/plain",
        key=f"save_{key_suffix}",
    )
    st.session_state[state_key] = "—"


def render_chat():
    for i, msg in enumerate(st.session_state.messages):
        role = msg["role"]
        with st.chat_message(role, avatar="🧑" if role == "user" else "🤖"):
            st.markdown(msg["content"])
            if msg.get("details"):
                render_retrieval_details(msg["details"])
            if role == "assistant" and msg.get("content", "").strip():
                render_download_dropdown(f"msg_{i}")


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
    "uploader_key": 0,
    "staged_files": [],
    "rejected_papers": [],
    "active_node": "",
    "node_trail": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Reload history from server if messages empty (e.g. after refresh)
if not st.session_state.messages and st.session_state.thread_id:
    history = load_history(st.session_state.thread_id)
    if history:
        st.session_state.messages = history


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("### BappyGPT")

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
    st.session_state.model = st.selectbox(
        "Model", options=model_options, index=idx,
        label_visibility="collapsed",
    )

    c_pause, c_resume = st.columns(2)
    with c_pause:
        if st.button(
            "⏸ Pause",
            use_container_width=True,
            disabled=not (
                st.session_state.workflow_running
                and not st.session_state.workflow_paused
            ),
        ):
            client.pause(st.session_state.thread_id)
            st.info("Pause requested.")
    with c_resume:
        if st.button(
            "▶ Resume",
            use_container_width=True,
            disabled=not st.session_state.workflow_paused,
        ):
            res = client.resume(
                st.session_state.thread_id,
                st.session_state.model,
                resume_value=True,
            )
            if res.get("status") == "completed" or res.get("answer"):
                add_message(
                    "assistant",
                    res.get("answer") or "Resumed.",
                    res.get("retrieval_details"),
                )
            st.session_state.workflow_paused = False
            st.session_state.workflow_running = False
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
            active = conv["thread_id"] == st.session_state.thread_id
            label = f"▶ {title}" if active else title
            if st.button(
                label, key=f"conv_{conv['thread_id']}",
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


# =========================================================
# TOPBAR
# =========================================================

status_class = "ok"
status_text = "Ready"
if st.session_state.workflow_running and not st.session_state.workflow_paused:
    status_class = "run"
    status_text = f"Working · {st.session_state.active_node or 'starting...'}"
elif st.session_state.workflow_paused:
    status_class = "warn"
    status_text = "Paused"
elif st.session_state.awaiting_paper_selection:
    status_class = "warn"
    status_text = "Waiting for paper selection"

st.markdown(
    f"<div style='display:flex;justify-content:space-between;align-items:center;"
    f"padding-bottom:8px;border-bottom:1px solid #2c313a;margin-bottom:14px;'>"
    f"<div style='font-weight:700;font-size:1.15rem;'>Agentic AI Chatbot</div>"
    f"<div><span class='status-pill {status_class}'>{status_text}</span></div></div>",
    unsafe_allow_html=True,
)


# =========================================================
# WELCOME + CHAT
# =========================================================

if not st.session_state.messages:
    st.markdown(
        "<div style='text-align:center;padding:60px 20px 20px;'>"
        "<h1 style='color:#e6e8eb;'>How can I help you today?</h1>"
        "<p style='color:#9aa4b2;'>Ask questions, upload documents, "
        "and research academic literature.</p></div>",
        unsafe_allow_html=True,
    )

render_chat()

if st.session_state.rejected_papers:
    with st.expander(
        f"▼ Full paper pool from last search "
        f"({len(st.session_state.rejected_papers)} not selected)"
    ):
        for i, p in enumerate(st.session_state.rejected_papers, start=1):
            md = p.get("metadata") or p
            st.markdown(
                f"**{i}. {md.get('title') or 'Untitled'}** — "
                f"{md.get('year') or 'n/a'}"
            )


# =========================================================
# INPUT
# =========================================================

up_col, txt_col = st.columns([1, 20])

with up_col:
    picked = st.file_uploader(
        "📎",
        type=["pdf", "docx", "txt", "md", "py", "csv"],
        accept_multiple_files=True,
        key=f"inline_uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
    )
    if picked:
        existing_names = {f["name"] for f in st.session_state.staged_files}
        for uf in picked:
            if uf.name not in existing_names:
                st.session_state.staged_files.append({
                    "name": uf.name,
                    "bytes": uf.getvalue(),
                })
        st.session_state.uploader_key += 1
        st.rerun()

if st.session_state.staged_files:
    rm_cols = st.columns(min(len(st.session_state.staged_files), 4))
    for i, f in enumerate(list(st.session_state.staged_files)):
        with rm_cols[i % 4]:
            if st.button(
                f"✕ {f['name']}",
                key=f"rm_staged_{i}",
                use_container_width=True,
            ):
                st.session_state.staged_files.pop(i)
                st.rerun()

with txt_col:
    placeholder = (
        "Type your paper selection or a question..."
        if st.session_state.awaiting_paper_selection
        else "Ask anything..."
    )
    prompt = st.chat_input(placeholder)


# =========================================================
# SEND
# =========================================================

if prompt or st.session_state.staged_files:
    if st.session_state.staged_files:
        upload_lines = []
        for f in st.session_state.staged_files:
            with st.spinner(f"Uploading {f['name']}..."):
                res = client.upload_document(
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
                    f"❌ {f['name']} — {res.get('message', 'failed')}"
                )
        add_message("user", "📎 Uploaded file(s)")
        add_message("assistant", "**Upload summary**\n\n" + "\n".join(upload_lines))
        st.session_state.staged_files = []
        st.session_state.uploader_key += 1

        if not prompt:
            prompt = "Summarize the documents I just uploaded."

    if prompt:
        add_message("user", prompt)
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        if st.session_state.awaiting_paper_selection:
            st.session_state.awaiting_paper_selection = False
            st.session_state.workflow_running = True
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Processing paper selection..."):
                    res = client.resume(
                        st.session_state.thread_id,
                        st.session_state.model,
                        resume_value=prompt,
                    )
                if res.get("status") == "awaiting_paper_selection":
                    add_message("assistant", res.get("message", ""))
                    st.markdown(res.get("message", ""))
                    st.session_state.awaiting_paper_selection = True
                elif res.get("error"):
                    st.error(res["error"])
                    add_message("assistant", f"Error: {res['error']}")
                else:
                    answer = res.get("answer") or "Done."
                    details = res.get("retrieval_details")
                    add_message("assistant", answer, details)
                    st.markdown(answer)
                    if details:
                        render_retrieval_details(details)
            st.session_state.workflow_running = False
            st.rerun()

        st.session_state.workflow_running = True
        st.session_state.node_trail = []
        with st.chat_message("assistant", avatar="🤖"):
            status_ph = st.empty()
            node_ph = st.empty()
            content_ph = st.empty()

            buffer = ""
            details_payload = None
            error_text = None
            awaiting_now = False
            paused_now = False

            status_ph.markdown(
                f"<span class='status-pill run'>"
                f"<span class='agent-spinner'></span>Working…</span>",
                unsafe_allow_html=True,
            )

            for event in client.stream_chat(
                st.session_state.thread_id, prompt, st.session_state.model
            ):
                if not isinstance(event, dict):
                    continue
                if event.get("node_event"):
                    ne = event["node_event"]
                    node = ne.get("node") or ""
                    st.session_state.active_node = node
                    st.session_state.node_trail.append(node)
                    trail = " → ".join(st.session_state.node_trail[-6:])
                    node_ph.markdown(
                        f"<span class='status-pill run'>"
                        f"<span class='agent-spinner'></span>"
                        f"<b>{node}</b> &nbsp;·&nbsp; {trail}</span>",
                        unsafe_allow_html=True,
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
                if event.get("rejected_papers"):
                    st.session_state.rejected_papers = event["rejected_papers"]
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
                add_message("assistant", buffer or "Done.", details_payload)
                if details_payload:
                    render_retrieval_details(details_payload)

            if awaiting_now:
                st.session_state.awaiting_paper_selection = True
            if paused_now:
                st.session_state.workflow_paused = True

        st.session_state.workflow_running = False
        st.session_state.active_node = ""
        st.rerun()