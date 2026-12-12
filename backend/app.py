from dotenv import load_dotenv
import asyncio
import os
import certifi
from enum import Enum
import tempfile
import threading
import json
import re
import uuid
import time
from pathlib import Path
from starlette.background import BackgroundTask
import secrets
from datetime import datetime, timedelta, timezone
import jwt as pyjwt
from fastapi import FastAPI, Request, UploadFile, File, Form, Body, Depends, Header, HTTPException
from passlib.context import CryptContext
load_dotenv(override=True)
print(f"[ENV] key_prefix={os.getenv('OPENROUTER_API_KEY', '<missing>')[:12]}  cwd={os.getcwd()}")
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
import uvicorn
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.templating import Jinja2Templates
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from Agent.agents import get_agent, request_pause, clear_pause
import database.Database as database_ops
from Tools.Rag import document_rag_service
from Tools.user_memory import UserMemoryService
from Tools.query_expansion import (
    set_current_thread_id,
    reset_query_expansion_count,
)
app = FastAPI()
templates = Jinja2Templates(directory="Templates")
Path("uploads").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)
database_ops.init_db()
USER_MEMORY_SERVICE = UserMemoryService(database_ops)
MARKER_REGEX = r"\n*<!--RETRIEVAL_JSON:[\s\S]*?-->\s*$"
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")
JWT_SECRET = os.getenv("JWT_SECRET") or secrets.token_urlsafe(48)
JWT_ALG = "HS256"
JWT_EXP_MINUTES = int(os.getenv("JWT_EXP_MINUTES", "10080"))
if not os.getenv("JWT_SECRET"):
    print("[AUTH] JWT_SECRET not set — ephemeral secret; tokens "
          "invalidate on server restart.")
def create_access_token(user_id: int, email: str) -> str:
    now = datetime.now(timezone.utc)
    return pyjwt.encode(
        {
            "sub": str(user_id),
            "email": email,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=JWT_EXP_MINUTES)).timestamp()),
        },
        JWT_SECRET,
        algorithm=JWT_ALG,
    )
def decode_access_token(token: str) -> dict | None:
    try:
        return pyjwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
    except pyjwt.PyJWTError:
        return None
# class SignupRequest(BaseModel):
#     email: EmailStr
#     password: str = Field(min_length=8, max_length=128)
#     name: str | None = None
# class LoginRequest(BaseModel):
#     email: EmailStr
#     password: str

class AuthenticationService:
    """Handle account verification, registration, and access tokens."""

    def __init__(self, database_functions, password_context, token_factory, token_decoder):
        self._database_functions = database_functions
        self._password_context = password_context
        self._token_factory = token_factory
        self._token_decoder = token_decoder

    def get_current_user(self, authorization: str | None = None):
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(401, "Missing bearer token.")
        token = authorization.split(" ", 1)[1].strip()
        payload = self._token_decoder(token)
        if not payload:
            raise HTTPException(401, "Invalid or expired token.")
        try:
            user = self._database_functions.get_user_by_id(int(payload["sub"]))
        except (KeyError, ValueError, TypeError):
            raise HTTPException(401, "Invalid token subject.")
        if not user:
            raise HTTPException(401, "User no longer exists.")
        return user

    def register_account(self, email: str, name: str | None, password: str):
        if self._database_functions.get_user_by_email(email):
            raise HTTPException(409, "An account with that email already exists.")
        user = self._database_functions.create_user(
            email,
            self._password_context.hash(password),
            name,
        )
        if user is None:
            raise HTTPException(409, "An account with that email already exists.")
        try:
            if self._database_functions.count_users() == 1:
                count = self._database_functions.claim_orphaned_conversations(user.id)
                if count:
                    print(f"[AUTH] first user claimed {count} orphaned conv(s)")
        except Exception as exc:
            print(f"[AUTH] orphan claim skipped: {exc}")
        return {
            "token": self._token_factory(user.id, user.email),  # type: ignore
            "user": user.to_public_dict(),
        }

    def authenticate_credentials(self, email: str, password: str):
        user = self._database_functions.get_user_by_email(email)
        if not user or not self._password_context.verify(
            password, user.get_password_hash()
        ):
            raise HTTPException(401, "Invalid email or password.")
        return {
            "token": self._token_factory(user.id, user.email),  # type: ignore
            "user": user.to_public_dict(),
        }


_AUTH_SERVICE = AuthenticationService(
    database_functions=database_ops,
    password_context=pwd_context,
    token_factory=create_access_token,
    token_decoder=decode_access_token,
)


def get_current_user(authorization: str | None = Header(default=None)):
    return _AUTH_SERVICE.get_current_user(authorization)

def _require_thread(user, thread_id: str) -> None:
    if not database_ops.thread_owned_by(thread_id, user.id):
        raise HTTPException(404, "Thread not found.")
def _claim_thread(user, thread_id: str, title: str | None = None) -> None:
    if not database_ops.ensure_conversation(thread_id, user.id, title):
        raise HTTPException(404, "Thread not found.")
@app.post("/auth/signup")
async def signup(email: str = Body(...), name: str | None = Body(default=None), password: str = Body(...)):
    return _AUTH_SERVICE.register_account(email, name, password)
@app.post("/auth/login")
async def login(email: str = Body(...), password: str = Body(...)):
    return _AUTH_SERVICE.authenticate_credentials(email, password)
@app.get("/auth/me")
async def me(user=Depends(get_current_user)):
    return {"user": user.to_public_dict(),}

class RunType(str, Enum):
    CHAT = "chat"
    RESUME = "resume"

class Run:
    def __init__(self, request_id, thread_id, fingerprint, run_type: RunType):
        self._request_id = request_id
        self._thread_id = thread_id
        self._fingerprint = fingerprint
        self._run_type = run_type
        self._events = []
        self._done = False
        self._condition = threading.Condition()
        self._created_at = time.time()

    @property
    def request_id(self):
        return self._request_id

    @property
    def thread_id(self):
        return self._thread_id

    @property
    def fingerprint(self):
        return self._fingerprint

    @property
    def run_type(self):
        return self._run_type

    @property
    def created_at(self):
        return self._created_at

    @property
    def done(self):
        with self._condition:
            return self._done

    def publish(self, payload):
        with self._condition:
            self._events.append((len(self._events) + 1, payload))
            self._condition.notify_all()

    def finish(self):
        with self._condition:
            self._done = True
            self._condition.notify_all()

    def events_after(self, last_id):
        with self._condition:
            return [
                (seq, payload) for seq, payload in self._events
                if seq > last_id
            ], self._done

    def wait_for_update(self, timeout=10):
        with self._condition:
            self._condition.wait(timeout=timeout)

    def has_events_after(self, last_id):
        with self._condition:
            return any(seq > last_id for seq, _ in self._events)

class RunCoordinator:
    """Coordinate active conversations and reconnectable chat/resume runs."""

    def __init__(self):
        self._active_threads = set()
        self._active_lock = threading.Lock()
        self._chat_runs = {}
        self._chat_lock = threading.Lock()
        self._resume_runs = {}
        self._resume_lock = threading.Lock()

    def mark_started(self, thread_id):
        with self._active_lock:
            self._active_threads.add(thread_id)
        print(f"[RUN] started  thread={thread_id}")

    def mark_finished(self, thread_id):
        with self._active_lock:
            self._active_threads.discard(thread_id)
        print(f"[RUN] finished thread={thread_id}")

    def is_active(self, thread_id):
        with self._active_lock:
            return thread_id in self._active_threads

    def reserve_chat(self, request_id, thread_id, fingerprint):
        with self._chat_lock:
            run = self._chat_runs.get(request_id)
            if run is not None:
                if run.fingerprint != fingerprint:
                    return None, False, "request_id was already used for another request."
                return run, False, None
            with self._active_lock:
                if thread_id in self._active_threads:
                    return None, False, "A workflow is already running."
                self._active_threads.add(thread_id)
            run = Run(request_id, thread_id, fingerprint, run_type=RunType.CHAT)
            self._chat_runs[request_id] = run
            print(f"[RUN] started  thread={thread_id}")
            return run, True, None

    def reserve_resume(self, request_id, thread_id, fingerprint):
        with self._resume_lock:
            run = self._resume_runs.get(request_id)
            if run is not None:
                if run.fingerprint != fingerprint:
                    return None, False, "request_id was already used for another resume request."
                return run, False, None
            with self._active_lock:
                if thread_id in self._active_threads:
                    return None, False, "Already running."
                self._active_threads.add(thread_id)
            run = Run(request_id, thread_id, fingerprint, run_type=RunType.RESUME)
            self._resume_runs[request_id] = run
            return run, True, None

    def get_chat_run(self, request_id):
        with self._chat_lock:
            return self._chat_runs.get(request_id)

    def get_resume_run(self, request_id):
        with self._resume_lock:
            return self._resume_runs.get(request_id)


_RUN_COORDINATOR = RunCoordinator()


def mark_run_started(thread_id):
    return _RUN_COORDINATOR.mark_started(thread_id)


def mark_run_finished(thread_id):
    return _RUN_COORDINATOR.mark_finished(thread_id)


def is_run_active(thread_id):
    return _RUN_COORDINATOR.is_active(thread_id)
def chat_sse_event(event_id, payload):
    return (
        f"id: {event_id}\n"
        f"data:{json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
    )
async def stream_saved_run(run, after=0):
    last_id = after
    while True:
        available, finished = run.events_after(last_id)
        if available:
            for seq, payload in available:
                last_id = seq
                yield chat_sse_event(seq, payload)
                if payload.get("done") is True:
                    return
            continue
        if finished:
            return
        await asyncio.to_thread(run.wait_for_update, 10)
        has_new = run.has_events_after(last_id)
        finished = run.done
        if not has_new and not finished:
            yield ": keep-alive\n\n"
def get_graph_config(thread_id):
    return {"configurable": {"thread_id": thread_id}}
def get_graph_snapshot(agent, config):
    return agent.get_state(config)
def _snapshot_pending_nodes(snapshot):
    try:
        nxt = getattr(snapshot, "next", None)
        if nxt:
            return tuple(str(n) for n in nxt)
    except Exception:
        pass
    return ()
def _snapshot_interrupt_payloads(snapshot):
    payloads = []
    if snapshot is None:
        return payloads
    for task in getattr(snapshot, "tasks", ()) or ():
        for item in getattr(task, "interrupts", ()) or ():
            value = getattr(item, "value", None)
            if value is None and isinstance(item, dict):
                value = item.get("value")
            if isinstance(value, dict):
                payloads.append(value)
            elif isinstance(value, str):
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, dict):
                        payloads.append(parsed)
                except Exception:
                    pass
    vals = getattr(snapshot, "values", None) or {}
    if isinstance(vals, dict):
        for key in ("__interrupt__", "interrupt", "_interrupt"):
            v = vals.get(key)
            if isinstance(v, dict) and v not in payloads:
                payloads.append(v)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict) and item not in payloads:
                        payloads.append(item)
    return payloads
def is_graph_interrupted(snapshot):
    if snapshot is None:
        return False
    if _snapshot_interrupt_payloads(snapshot):
        return True
    if _snapshot_pending_nodes(snapshot):
        return True
    return False
def get_interrupt_details(snapshot):
    if snapshot is None:
        return None
    payloads = _snapshot_interrupt_payloads(snapshot)
    if payloads:
        return payloads[0]
    vals = getattr(snapshot, "values", None) or {}
    wf = str(vals.get("workflow_status") or "")
    nxt = _snapshot_pending_nodes(snapshot)
    if wf == "awaiting_paper_selection" or "freshness_selection" in nxt:
        return {
            "type": "paper_selection",
            "message": "Please tell me which papers you want to process.",
            "papers": vals.get("research_papers") or [],
        }
    if nxt:
        return {
            "type": "pause",
            "thread_id": vals.get("thread_id"),
            "node": nxt[0] if nxt else "",
        }
    return None
def get_interrupt_papers(interrupt_details):
    if not isinstance(interrupt_details, dict):
        return []
    papers = interrupt_details.get("papers", [])
    return papers if isinstance(papers, list) else []
def _msg_role(msg):
    if isinstance(msg, dict):
        return str(msg.get("role") or msg.get("type") or "").lower()
    return (getattr(msg, "type", "") or type(msg).__name__).lower()
def _msg_content(msg):
    if isinstance(msg, dict):
        return msg.get("content")
    return getattr(msg, "content", None)
def extract_final_text(state):
    if not isinstance(state, dict):
        return ""
    current_agent = str(state.get("current_agent", ""))
    output_mode = str(state.get("output_mode", "answer"))
    print(f"[EXTRACT] current_agent={current_agent!r}")
    if output_mode == "report" and current_agent in {"writer_agent", "critic_agent"}:
        for key in ("report_content", "report"):
            value = state.get(key)
            if isinstance(value, str) and value.strip():
                print(f"[EXTRACT] using {key} (from {current_agent})")
                return value.strip()
    answer = state.get("answer")
    if isinstance(answer, str) and answer.strip():
        print("[EXTRACT] using state['answer']")
        return answer.strip()
    return ""
def format_papers_as_text(papers):
    if not isinstance(papers, list) or not papers:
        return "No papers available."
    lines = [
        f"I found {len(papers)} research paper(s).",
        "",
        "Please tell me which papers you want to use:",
        "",
    ]
    for idx, paper in enumerate(papers, start=1):
        if not isinstance(paper, dict):
            continue
        md = paper.get("metadata") or paper
        num = paper.get("number", idx)
        title = md.get("title", "Untitled")
        authors = md.get("authors", "")
        year = md.get("year", "")
        journal = md.get("journal", "")
        doi = md.get("doi", "")
        rel = md.get("relevance_score")
        pdf = (
            md.get("pdf_url")
            or md.get("extraction_pdf_url")
            or md.get("citation_pdf_url")
        )
        if isinstance(authors, list):
            authors = ", ".join(str(a) for a in authors if a)
        lines.append(f"**{num}. {title}**")
        parts = []
        if authors:
            parts.append(f"Authors: {authors}")
        if year:
            parts.append(f"Year: {year}")
        if journal:
            parts.append(f"Journal: {journal}")
        if rel is not None:
            try:
                parts.append(f"Relevance: {float(rel):.4f}")
            except (TypeError, ValueError):
                parts.append(f"Relevance: {rel}")
        if parts:
            lines.append("   " + " | ".join(parts))
        if doi:
            lines.append(f"   DOI: {doi}")
        if pdf:
            lines.append(f"   PDF: {pdf}")
        lines.append("")
    lines.extend([
        "---",
        "Examples:",
        '  - "Select 1, 3, and 5"',
        '  - "All papers"',
        '  - "All except paper 2"',
        '  - "Search for more papers"',
        "  - Or just ask a question about the papers",
    ])
    return "\n".join(lines)
def format_analytics_as_text(analytics):
    if not isinstance(analytics, dict):
        return ""
    lines = []
    rag = analytics.get("academic_rag_statistics") or {}
    if rag:
        lines.extend([
            "",
            "---",
            "",
            "**Research Workflow Analytics**",
            "",
        ])
        num_urls = rag.get("num_urls")
        k_final = rag.get("k_final")
        candidate_k = rag.get("candidate_k")
        total_url_chunks = rag.get("total_chunks_for_urls")
        if any(v is not None for v in (num_urls, k_final, candidate_k)):
            budget_parts = []
            if num_urls is not None:
                budget_parts.append(f"{num_urls} URL(s) with chunks")
            if total_url_chunks is not None:
                budget_parts.append(f"{total_url_chunks} chunks total")
            if k_final is not None:
                budget_parts.append(f"final K = {k_final}")
            if candidate_k is not None:
                budget_parts.append(f"candidate K = {candidate_k}")
            if budget_parts:
                lines.append(
                    "**Dynamic retrieval budget:** "
                    + " → ".join(budget_parts)
                )
        ann = rag.get("ann_count", 0)
        bm25 = rag.get("bm25_count", 0)
        rrf = rag.get("rrf_count", 0)
        final_count = rag.get("final_count", 0)
        if any([ann, bm25, rrf, final_count]):
            lines.append(
                f"**Retrieval pipeline:** ANN {ann} → BM25 {bm25} → "
                f"RRF {rrf} → Final {final_count}"
            )
        quality = rag.get("quality_score") or analytics.get("quality_score")
        if quality is not None:
            try:
                lines.append(f"**RAG quality score:** {float(quality):.2f}/10")
            except (TypeError, ValueError):
                pass
        chunks_avg = rag.get("chunks_avg") or analytics.get("chunks_avg")
        if chunks_avg is not None:
            try:
                lines.append(
                    f"**Avg normalized chunk score:** {float(chunks_avg):.4f}"
                )
            except (TypeError, ValueError):
                pass
        if rag.get("original_query"):
            lines.append(f"**Original query:** {rag['original_query']}")
        if rag.get("query") and rag.get("query") != rag.get("original_query"):
            lines.append(f"**Expanded query:** {rag['query']}")
    selected = analytics.get("selected_papers") or []
    references = analytics.get("references") or []
    processed = analytics.get("processed_papers") or []
    excluded = analytics.get("excluded_papers") or []
    ingested = analytics.get("ingested_paper_chunks") or {}
    display_papers = (
        references if references
        else (selected if selected else processed)
    )
    if display_papers:
        lines.extend([
            "",
            f"**Papers used in report ({len(display_papers)}):**",
        ])
        for i, p in enumerate(display_papers, start=1):
            if not isinstance(p, dict):
                continue
            md = p.get("metadata") or p
            title = md.get("title", "Untitled")
            year = md.get("year", "")
            oa = md.get("relevance_score") or p.get("openalex_relevance_score")
            doi = str(md.get("doi") or "").strip().lower()
            for prefix in (
                "https://doi.org/",
                "http://doi.org/",
                "https://dx.doi.org/",
                "http://dx.doi.org/",
                "doi:",
            ):
                if doi.startswith(prefix):
                    doi = doi[len(prefix):]
                    break
            doi = doi.rstrip("/")
            sid = f"doi:{doi}" if doi else ""
            if not sid and md.get("openalex_id"):
                sid = f"openalex:{str(md['openalex_id']).strip()}"
            cg = ingested.get(sid) if sid else None
            entry = f"{i}. **{title}**"
            if year:
                entry += f" ({year})"
            if oa is not None:
                try:
                    entry += f" · OpenAlex {float(oa):.3f}"
                except (TypeError, ValueError):
                    pass
            if cg:
                entry += f" · {cg} chunks"
            lines.append(entry)
    if excluded:
        lines.extend([
            "",
            f"**Papers selected but excluded ({len(excluded)}):**",
        ])
        for i, p in enumerate(excluded, start=1):
            if not isinstance(p, dict):
                continue
            title = p.get("title", "Untitled")
            year = p.get("year", "")
            reason = p.get("reason", "")
            entry = f"{i}. **{title}**"
            if year:
                entry += f" ({year})"
            if reason:
                entry += f" — {reason}"
            lines.append(entry)
    ev = analytics.get("critic_evaluation") or {}
    weighted = ev.get("weighted_score") or analytics.get("critic_quality_score")
    threshold = ev.get("approval_threshold")
    approved = ev.get("report_approved")
    if approved is None:
        approved = analytics.get("report_approved")
    rev = ev.get("revision_count", analytics.get("revision_count", 0))
    max_r = ev.get("max_retries", analytics.get("max_retries"))
    if weighted is not None or approved is not None:
        lines.extend(["", "**Critic evaluation:**"])
        if weighted is not None:
            try:
                s = f"- Weighted score: {float(weighted):.4f}"
                if threshold is not None:
                    try:
                        s += f" (threshold {float(threshold):.2f})"
                    except (TypeError, ValueError):
                        pass
                lines.append(s)
            except (TypeError, ValueError):
                pass
        if approved is not None:
            lines.append(f"- Approved: {'Yes' if approved else 'No'}")
        if max_r is not None:
            lines.append(f"- Revisions: {rev}/{max_r}")
        else:
            lines.append(f"- Revisions: {rev}")
    fb = analytics.get("critic_feedback") or []
    if fb:
        lines.extend(["", f"**Issues ({len(fb)}):**"])
        for i, issue in enumerate(fb, start=1):
            if not isinstance(issue, dict):
                continue
            sev = issue.get("severity", "")
            sec = issue.get("section", "")
            claim = issue.get("problematic_claim", "")
            claim = claim[:180] + "..." if len(claim) > 180 else claim
            pre = f"[{sev}] " if sev else ""
            sec_s = f"({sec}) " if sec else ""
            lines.append(f"{i}. {pre}{sec_s}{claim}")
    return "\n".join(lines)
def make_json_safe(value):
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        try:
            return make_json_safe(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            return make_json_safe(value.dict())
        except Exception:
            pass
    return str(value)
def build_retrieval_details(state):
    if not isinstance(state, dict):
        return None
    chunks = state.get("retrieved_chunks") or []
    if not chunks:
        return None
    papers_by_id = {}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        md = chunk.get("metadata") or {}
        pm = md.get("paper_metadata") or {}
        pid = (
            md.get("paper_id")
            or pm.get("paper_id")
            or pm.get("openalex_id")
            or pm.get("doi")
            or pm.get("title")
            or "unknown"
        )
        pid = str(pid)
        if pid not in papers_by_id:
            src = (
                md.get("source")
                or pm.get("extraction_pdf_url")
                or pm.get("source_url")
                or pm.get("citation_pdf_url")
                or pm.get("pdf_url")
            )
            papers_by_id[pid] = {
                "paper_id": pid,
                "title": pm.get("title", "Untitled"),
                "year": pm.get("year"),
                "doi": pm.get("doi"),
                "source_url": src,
                "openalex_relevance": pm.get("relevance_score"),
                "chunks": [],
            }
        papers_by_id[pid]["chunks"].append({
            "content": chunk.get("content", ""),
            "raw_score": md.get("raw_cross_encoder_score"),
            "normalized_score": md.get("normalized_score"),
            "chunk_id": md.get("chunk_id"),
        })
    rag = state.get("academic_rag_statistics") or {}
    return {
        "query": (
            rag.get("original_query")
            or state.get("original_query")
            or state.get("query")
            or ""
        ),
        "retrieval_query": rag.get("query") or state.get("query") or "",
        "retrieval_mode": rag.get("retrieval_mode"),
        "papers": list(papers_by_id.values()),
    }
def append_retrieval_marker(text, details):
    if details is None:
        return text
    try:
        j = json.dumps(make_json_safe(details), ensure_ascii=False, default=str)
    except Exception as exc:
        print(f"[MARKER] serialize failed: {exc}")
        return text
    return text + "\n\n<!--RETRIEVAL_JSON:" + j + "-->"
def build_analytics_payload(agent, config, thread_id):
    try:
        snap = agent.get_state(config)
        if snap is None:
            return None
        s = snap.values or {}
        payload = {
            "thread_id": thread_id,
            "academic_rag_statistics": s.get("academic_rag_statistics") or {},
            "retrieved_chunks": s.get("retrieved_chunks") or [],
            "papers_avg": s.get("papers_avg"),
            "chunks_avg": s.get("chunks_avg"),
            "paper_coverage": s.get("paper_coverage"),
            "quality_score": s.get("quality_score"),
            "research_papers": s.get("research_papers") or [],
            "selected_papers": s.get("selected_papers") or [],
            "processed_papers": s.get("processed_papers") or [],
            "failed_papers": s.get("failed_papers") or [],
            "excluded_papers": s.get("excluded_papers") or [],
            "references": s.get("references") or [],
            "citations": s.get("citations") or [],
            "retrieval_budget": s.get("retrieval_budget") or {},
            "ingested_paper_chunks": s.get("ingested_paper_chunks") or {},
            "critic_quality_score": s.get("critic_quality_score"),
            "critic_evaluation": s.get("critic_evaluation") or {},
            "critic_feedback": s.get("critic_feedback") or [],
            "critique": s.get("critique") or "",
            "report_approved": s.get("report_approved"),
            "revision_count": s.get("revision_count", 0),
            "max_retries": s.get("max_retries"),
            "report_history": s.get("report_history") or [],
            "report_status": s.get("report_status"),
            "report_available": s.get("report_available"),
            "quality_target_met": s.get("quality_target_met"),
        }
        return make_json_safe(payload)
    except Exception as exc:
        print(f"[ANALYTICS ERROR] {exc}")
        return None
def compute_rejected_papers(state):
    if not isinstance(state, dict):
        return []
    research = state.get("research_papers") or []
    selected = state.get("selected_papers") or []
    def _id(p):
        m = p.get("metadata") or p
        return (
            m.get("openalex_id")
            or m.get("doi")
            or str(m.get("title", "")).lower()
        )
    sel_ids = {_id(p) for p in selected if p}
    return [p for p in research if p and _id(p) not in sel_ids]
def sse_data(payload):
    return f"data:{json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
def dump_state_summary(state, tag=""):
    if not isinstance(state, dict):
        print(f"[STATE{tag}] <not a dict>")
        return
    try:
        print(
            f"[STATE{tag}] "
            f"workflow_status={state.get('workflow_status')!r} | "
            f"current_agent={state.get('current_agent')!r} | "
            f"next_agent={state.get('next_agent')!r} | "
            f"task_type={state.get('task_type')!r} | "
            f"output_mode={state.get('output_mode')!r} | "
            f"research_papers={len(state.get('research_papers') or [])} | "
            f"selected_papers={len(state.get('selected_papers') or [])} | "
            f"processed_papers={len(state.get('processed_papers') or [])} | "
            f"messages={len(state.get('messages') or [])} | "
            f"error={state.get('error')!r}"
        )
    except Exception as exc:
        print(f"[STATE{tag}] dump failed: {exc}")
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )
@app.get("/conversations")
async def conversations(user=Depends(get_current_user)):
    items = database_ops.list_conversations(user.id)
    return {
        "conversations": [
            {
                "thread_id": it.thread_id,
                "title": it.title,
                "created_at": it.created_at.isoformat(),
                "updated_at": it.updated_at.isoformat(),
            }
            for it in items
        ]
    }
@app.get("/history/{thread_id}")
async def history(thread_id: str, user=Depends(get_current_user)):
    _require_thread(user, thread_id)
    msgs = database_ops.get_chat_history(thread_id, user.id)
    return {
        "messages": [
            {"role": m.role, "content": m.content}
            for m in msgs
        ]
    }
@app.get("/documents/{thread_id}")
async def list_documents(
    thread_id: str,
    model: str = "",
    user=Depends(get_current_user),
):
    if not database_ops.thread_owned_by(thread_id, user.id):
        return {"documents": []}
    try:
        agent = get_agent(model)
        config = get_graph_config(thread_id)
        snap = agent.get_state(config)
        if snap is None:
            return {"documents": []}
        s = snap.values or {}
        docs = (
            s.get("processed_documents")
            or s.get("uploaded_documents")
            or []
        )
        return {
            "documents": [
                {
                    "document_id": d.get("document_id"),
                    "filename": d.get("filename"),
                    "status": d.get("status", "processed"),
                }
                for d in docs
                if isinstance(d, dict)
            ]
        }
    except Exception as exc:
        print(f"[DOCUMENTS] {exc}")
        return {"documents": []}
@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    thread_id: str = Form(...),
    model: str = Form("nvidia/nemotron-3.5-super-vl:free"),
    user=Depends(get_current_user),
):
    _claim_thread(user, thread_id, "Uploaded document")
    try:
        allowed = [".pdf", ".docx", ".txt", ".md", ".py", ".csv"]
        filename = file.filename or "uploaded_file"
        suffix = Path(filename).suffix.lower()
        if suffix not in allowed:
            return JSONResponse(
                {"success": False, "message": "Unsupported file type."},
                status_code=400,
            )
        file_id = str(uuid.uuid4())
        safe = filename.replace(" ", "_")
        file_path = f"uploads/{file_id}_{safe}"
        with open(file_path, "wb") as f:
            f.write(await file.read())
        print(f"[UPLOAD] saved {file_path}")
        result = document_rag_service.add_document(
            file_path=file_path,
            thread_id=thread_id,
        )
        chunks = result.get("chunks", 0) if isinstance(result, dict) else 0
        print(f"[UPLOAD] indexed {chunks} chunks")
        try:
            agent = get_agent(model)
            config = get_graph_config(thread_id)
            existing_docs = []
            try:
                snap = agent.get_state(config)
                if snap and snap.values:
                    existing_docs = list(
                        snap.values.get("uploaded_documents") or []
                    )
            except Exception:
                pass
            new_doc = {
                "document_id": file_id,
                "filename": filename,
                "file_path": file_path,
                "file_type": suffix,
                "thread_id": thread_id,
                "status": "processed",
            }
            try:
                agent.update_state(
                    config,
                    {"uploaded_documents": existing_docs + [new_doc]},
                )
                print(
                    f"[UPLOAD] state updated, "
                    f"docs now={len(existing_docs) + 1}"
                )
            except Exception as e:
                print(f"[UPLOAD] state update failed: {e}")
        except Exception as e:
            print(f"[UPLOAD] graph update error: {e}")
        database_ops.save_chat_message(thread_id, "user", f"📎 Uploaded {filename}", user.id)
        database_ops.save_chat_message(
            thread_id,
            "assistant",
            f"✅ Uploaded **{filename}** — {chunks} chunks created.",
            user.id,
        )
        return JSONResponse({
            "success": True,
            "message": f"Uploaded {filename} and created {chunks} chunks.",
            "chunks": chunks,
        })
    except Exception as e:
        print(f"[UPLOAD ERROR] {e}")
        return JSONResponse(
            {"success": False, "message": str(e)},
            status_code=500,
        )
@app.get("/reports")
async def api_list_reports(
    user=Depends(get_current_user),
    approved_only: bool = False,
    min_critic_score: float | None = None,
    limit: int = 200,
):
    items = database_ops.list_reports(
        user.id,
        limit=limit,
        approved_only=approved_only,
        min_critic_score=min_critic_score,
    )
    return {
        "reports": [
            {
                "id": r.id,
                "thread_id": r.thread_id,
                "report_format": r.report_format,
                "critic_score": r.critic_score,
                "report_approved": r.report_approved,
                "revision_count": r.revision_count,
                "quality_target_met": r.quality_target_met,
                "created_at": r.created_at.isoformat() if r.created_at is not None else None,
                "excerpt": (r.report_content or "")[:200],
            }
            for r in items
        ]
    }
@app.get("/reports/by-thread/{thread_id}")
async def api_reports_for_thread(
    thread_id: str,
    user=Depends(get_current_user),
):
    if not database_ops.thread_owned_by(thread_id, user.id):
        raise HTTPException(404, "Thread not found.")
    items = database_ops.reports_for_thread(thread_id, user.id)
    return {
        "reports": [
            {
                "id": r.id,
                "critic_score": r.critic_score,
                "report_approved": r.report_approved,
                "revision_count": r.revision_count,
                "created_at": r.created_at.isoformat() if r.created_at is not None else None,
                "excerpt": (r.report_content or "")[:200],
            }
            for r in items
        ]
    }
@app.get("/reports/{report_id}")
async def api_get_report(
    report_id: int,
    user=Depends(get_current_user),
):
    r = database_ops.get_report(report_id, user.id)
    if r is None:
        raise HTTPException(404, "Report not found.")
    return {
        "report": {
            "id": r.id,
            "thread_id": r.thread_id,
            "user_id": r.user_id,
            "report_content": r.report_content,
            "report_format": r.report_format,
            "critic_score": r.critic_score,
            "report_approved": r.report_approved,
            "revision_count": r.revision_count,
            "quality_target_met": r.quality_target_met,
            "analytics": r.analytics,
            "retrieval_details": r.retrieval_details,
            "created_at": r.created_at.isoformat() if r.created_at is not None else None,
        }
    }
@app.post("/chat/stream")
async def chat_stream(
    request: Request,
    user=Depends(get_current_user),
):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse(
            {"error": "Invalid JSON body."},
            status_code=400,
        )
    if not isinstance(data, dict):
        return JSONResponse(
            {"error": "JSON body must be an object."},
            status_code=400,
        )
    user_message = data.get("message", "")
    thread_id = data.get("thread_id", "")
    selected_model = data.get("model", "nvidia/nemotron-3.5-super-vl:free")
    request_id = data.get("request_id")
    if not isinstance(user_message, str) or not user_message.strip():
        return JSONResponse({"error": "Message is required."}, status_code=400)
    if not isinstance(thread_id, str) or not thread_id.strip():
        return JSONResponse({"error": "thread_id is required."}, status_code=400)
    if not isinstance(selected_model, str) or not selected_model.strip():
        return JSONResponse({"error": "model must be a string."}, status_code=400)
    if not isinstance(request_id, str) or not request_id.strip():
        return JSONResponse({"error": "request_id is required."}, status_code=400)
    thread_id = thread_id.strip()
    request_id = request_id.strip()
    try:
        _claim_thread(user, thread_id, user_message)
    except HTTPException as exc:
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
    fingerprint = (user.id, thread_id, selected_model, user_message)
    run, start_new, registry_error = _RUN_COORDINATOR.reserve_chat(
        request_id, thread_id, fingerprint
    )
    if registry_error:
        return JSONResponse({"error": registry_error}, status_code=409)
    if run is None:
        return JSONResponse(
            {"error": "Could not create chat run."},
            status_code=409,
        )
    if start_new:
        try:
            print("\n================ /chat/stream ================")
            print(
                f"[CHAT] thread={thread_id} "
                f"model={selected_model} "
                f"request_id={request_id} "
                f"user_id={user.id}"
            )
            print(f"[CHAT] message={user_message!r}")
            agent = get_agent(selected_model)
            saved_messages = database_ops.get_chat_history(
                thread_id, user.id
            )
            conversation_history = [
                {"role": row.role, "content": row.content}
                for row in saved_messages[-12:]
                if row.role in {"user", "assistant"} and row.content   # type: ignore
            ]
            saved_reports = database_ops.reports_for_thread(
                thread_id, user.id
            )
            prior_report_context = (
                str(saved_reports[0].report_content or "").strip()
                if saved_reports else ""
            )
            if len(prior_report_context) > 12000:
                prior_report_context = (
                    prior_report_context[:9000]
                    + "\n...[middle of report omitted]...\n"
                    + prior_report_context[-3000:]
                )
            database_ops.save_chat_message(thread_id, "user", user_message, user.id)
            config = get_graph_config(thread_id)
        except Exception as exc:
            print(f"[CHAT START ERROR] {exc}")
            run.publish({"error": str(exc)})
            run.publish({"done": True})
            run.finish()
            mark_run_finished(thread_id)
            return JSONResponse({"error": str(exc)}, status_code=500)
        def run_agent():
            try:
                set_current_thread_id(thread_id)
                reset_query_expansion_count()
                memory_save_result = USER_MEMORY_SERVICE.remember_explicit_facts(
                    user_id=user.id,
                    thread_id=thread_id,
                    message=user_message,
                )
                if memory_save_result:
                    print(f"[USER MEMORY] {memory_save_result}")
                user_memory = USER_MEMORY_SERVICE.get_user_profile(user.id)
                inputs = {
                    "thread_id": thread_id,
                    "user_id": user.id,
                    "user_memory": user_memory,
                    "conversation_history": conversation_history,
                    "prior_report_context": prior_report_context,
                    "user_message": user_message,
                    "messages": [HumanMessage(content=user_message)],
                }
                run.publish({
                    "node_event": {
                        "node": "supervisor",
                        "phase": "starting",
                    }
                })
                for chunk in agent.stream(
                    inputs,
                    config=config,
                    stream_mode="updates",
                ):
                    if isinstance(chunk, dict):
                        for node_name in chunk.keys():
                            print(f"[STREAM] node completed: {node_name}")
                            run.publish({
                                "node_event": {
                                    "node": node_name,
                                    "phase": "completed",
                                }
                            })
                snap = get_graph_snapshot(agent, config)
                result = snap.values if snap else {}
                dump_state_summary(result, tag=" post-stream")
                pending_nodes = _snapshot_pending_nodes(snap)
                interrupted = is_graph_interrupted(snap)
                wf_status = str(result.get("workflow_status") or "")
                paper_pending = (
                    wf_status == "awaiting_paper_selection"
                    or "freshness_selection" in pending_nodes
                )
                if interrupted or paper_pending:
                    details = get_interrupt_details(snap)
                    if details is None and paper_pending:
                        details = {
                            "type": "paper_selection",
                            "message": (
                                "Please tell me which papers "
                                "you want to process."
                            ),
                            "papers": result.get("research_papers") or [],
                        }
                    itype = details.get("type") if details else None
                    print(
                        f"[INTERRUPT] type={itype!r} "
                        f"thread={thread_id}"
                    )
                    if itype == "paper_selection":
                        papers = get_interrupt_papers(details)
                        if not papers:
                            papers = result.get("research_papers") or []
                        txt = format_papers_as_text(papers)
                        database_ops.save_chat_message(thread_id, "assistant", txt, user.id)
                        run.publish({
                            "status": "awaiting_paper_selection",
                            "message": txt,
                            "papers": make_json_safe(papers),
                        })
                    else:
                        msg = (
                            "Research workflow paused. "
                            "Click Resume to continue."
                        )
                        database_ops.save_chat_message(thread_id, "assistant", msg, user.id)
                        run.publish({
                            "status": "paused",
                            "message": msg,
                        })
                    return
                if wf_status in {
                    "freshness_no_papers",
                    "freshness_failed",
                }:
                    fallback = (
                        result.get("error")
                        or extract_final_text(result)
                        or "The research search failed. Please try again."
                    )
                    database_ops.save_chat_message(thread_id, "assistant", fallback, user.id)
                    run.publish({"token": fallback})
                    return
                final_answer = extract_final_text(result)
                if not final_answer:
                    state_err = result.get("error")
                    if isinstance(state_err, str) and state_err.strip():
                        final_answer = f"⚠️ {state_err}"
                    else:
                        final_answer = (
                            "The workflow finished, but no answer or "
                            "report content was returned. Check server logs."
                        )
                report_content = result.get("report_content") or result.get("report")
                is_report_result = (
                    result.get("output_mode") == "report"
                    and result.get("current_agent") in {"writer_agent", "critic_agent"}
                    and isinstance(report_content, str)
                    and bool(report_content.strip())
                )
                analytics = (
                    build_analytics_payload(agent, config, thread_id)
                    if is_report_result else None
                )
                if analytics is not None:
                    atxt = format_analytics_as_text(analytics)
                    if atxt:
                        final_answer = final_answer + "\n\n" + atxt
                details = build_retrieval_details(result)
                save_text = append_retrieval_marker(final_answer, details)
                database_ops.save_chat_message(thread_id, "assistant", save_text, user.id)
                if is_report_result:
                    try:
                        safe_retrieval_details = (
                            make_json_safe(details) if details else None
                        )
                        database_ops.save_report(
                            thread_id=thread_id,
                            user_id=user.id,
                            report_content=report_content, # type: ignore
                            analytics=analytics,
                            retrieval_details=(
                                safe_retrieval_details
                                if isinstance(safe_retrieval_details, dict)
                                else None
                            ),
                            critic_score=result.get("critic_quality_score"),
                            report_approved=result.get("report_approved"),
                            revision_count=result.get("revision_count", 0) or 0,
                            quality_target_met=result.get("quality_target_met"),
                        )
                    except Exception as exc:
                        print(f"[REPORT SAVE] failed: {exc}")
                run.publish({"token": final_answer})
                if details is not None:
                    run.publish({
                        "retrieval_details": make_json_safe(details)
                    })
                rejected = compute_rejected_papers(result)
                if rejected:
                    run.publish({
                        "rejected_papers": make_json_safe(rejected)
                    })
            except Exception as exc:
                print(f"[CHAT ERROR] {exc}")
                import traceback
                traceback.print_exc()
                run.publish({"error": str(exc)})
            finally:
                mark_run_finished(thread_id)
                clear_pause(thread_id)
                try:
                    reset_query_expansion_count()
                except Exception:
                    pass
                run.publish({"done": True})
                run.finish()
        threading.Thread(target=run_agent, daemon=True).start()
    return StreamingResponse(
        stream_saved_run(run, after=0),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
@app.get("/chat/reconnect/{request_id}")
async def reconnect_chat(
    request_id: str,
    after: int = 0,
    user=Depends(get_current_user),
):
    run = _RUN_COORDINATOR.get_chat_run(request_id)
    if run is None or not database_ops.thread_owned_by(run.thread_id, user.id):
        return JSONResponse(
            {"error": "This run is no longer available."},
            status_code=404,
        )
    return StreamingResponse(
        stream_saved_run(run, after=max(0, after)),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
@app.post("/pause")
async def pause_workflow(
    request: Request,
    user=Depends(get_current_user),
):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse(
            {"success": False, "message": "Invalid JSON."},
            status_code=400,
        )
    if not isinstance(data, dict):
        return JSONResponse(
            {"success": False, "message": "JSON body must be an object."},
            status_code=400,
        )
    thread_id = data.get("thread_id", "")
    if not thread_id:
        return JSONResponse(
            {"success": False, "message": "Thread ID required."},
            status_code=400,
        )
    if not database_ops.thread_owned_by(thread_id, user.id):
        return JSONResponse(
            {"success": False, "message": "Thread not found."},
            status_code=404,
        )
    if not is_run_active(thread_id):
        return JSONResponse(
            {"success": False, "message": "No active workflow."},
            status_code=409,
        )
    request_pause(thread_id)
    print(f"[PAUSE] requested for {thread_id}")
    return {"success": True, "message": "Pause requested."}
def perform_resume(thread_id, model, resume_value, run, user_id):
    print("\n================ /resume ================")
    print(f"[RESUME] thread={thread_id} model={model} user_id={user_id}")
    print(f"[RESUME] resume_value={resume_value!r}")
    agent = get_agent(model)
    config = get_graph_config(thread_id)
    snap = get_graph_snapshot(agent, config)
    dump_state_summary(snap.values if snap else {}, tag=" pre-resume")
    pending_nodes = _snapshot_pending_nodes(snap)
    payloads = _snapshot_interrupt_payloads(snap)
    interrupted = is_graph_interrupted(snap)
    print(f"[RESUME] pending_nodes={pending_nodes}")
    print(f"[RESUME] interrupt_payloads={len(payloads)}")
    print(f"[RESUME] interrupted={interrupted}")
    state_vals = snap.values if snap else {}
    wf_status = str(state_vals.get("workflow_status") or "")
    details = get_interrupt_details(snap) if snap else None
    if details is None and wf_status == "awaiting_paper_selection":
        details = {
            "type": "paper_selection",
            "message": "Please tell me which papers you want to process.",
            "papers": state_vals.get("research_papers") or [],
        }
    if details is None:
        run.publish({"error": "No interrupted workflow."})
        run.publish({"done": True})
        run.finish()
        return
    itype = details.get("type")
    print(f"[RESUME] interrupt type={itype!r}")
    if itype == "paper_selection" and (
        not isinstance(resume_value, str)
        or not resume_value.strip()
    ):
        papers = get_interrupt_papers(details)
        if not papers:
            papers = state_vals.get("research_papers") or []
        txt = format_papers_as_text(papers)
        run.publish({
            "status": "awaiting_paper_selection",
            "message": txt,
            "papers": make_json_safe(papers),
        })
        run.publish({"done": True})
        run.finish()
        return
    if itype == "paper_selection":
        resume_val = resume_value.strip()
    elif itype == "pause":
        resume_val = True
    else:
        run.publish({"error": f"Unsupported interrupt: {itype}"})
        run.publish({"done": True})
        run.finish()
        return
    if itype == "paper_selection":
        database_ops.save_chat_message(thread_id, "user", resume_val, user_id) # type: ignore
    clear_pause(thread_id)
    run.publish({
        "node_event": {"node": "resume", "phase": "starting"}
    })
    for chunk in agent.stream(
        Command(resume=resume_val),
        config=config,
        stream_mode="updates",
    ):
        if not isinstance(chunk, dict):
            continue
        for node_name, node_update in chunk.items():
            print(f"[STREAM] node completed: {node_name}")
            payload = {
                "node_event": {
                    "node": node_name,
                    "phase": "completed",
                }
            }
            if isinstance(node_update, dict):
                if "revision_count" in node_update:
                    payload["node_event"]["revision_count"] = (
                        node_update["revision_count"]
                    )
                if node_name == "critic_agent":
                    payload["node_event"]["score"] = (
                        node_update.get("critic_quality_score")
                    )
                    payload["node_event"]["approved"] = (
                        node_update.get("report_approved")
                    )
                    payload["node_event"]["issues"] = len(
                        node_update.get("critic_feedback") or []
                    )
            run.publish(payload)
    snap2 = get_graph_snapshot(agent, config)
    result = snap2.values if snap2 else {}
    dump_state_summary(result, tag=" post-resume")
    details2 = get_interrupt_details(snap2) if snap2 else None
    wf2 = str(result.get("workflow_status") or "")
    if details2 is None and wf2 == "awaiting_paper_selection":
        details2 = {
            "type": "paper_selection",
            "message": "Please tell me which papers you want to process.",
            "papers": result.get("research_papers") or [],
        }
    if details2 is not None:
        nt = details2.get("type")
        print(f"[RESUME] new interrupt: {nt!r}")
        if nt == "paper_selection":
            papers = get_interrupt_papers(details2)
            if not papers:
                papers = result.get("research_papers") or []
            txt = format_papers_as_text(papers)
            database_ops.save_chat_message(thread_id, "assistant", txt, user_id)
            run.publish({
                "status": "awaiting_paper_selection",
                "message": txt,
                "papers": make_json_safe(papers),
            })
            run.publish({"done": True})
            run.finish()
            return
        msg = "Research workflow paused."
        database_ops.save_chat_message(thread_id, "assistant", msg, user_id)
        run.publish({"status": "paused", "message": msg})
        run.publish({"done": True})
        run.finish()
        return
    final_text = extract_final_text(result) or "Workflow completed."
    report_content = result.get("report_content") or result.get("report")
    is_report_result = (
        result.get("output_mode") == "report"
        and result.get("current_agent") in {"writer_agent", "critic_agent"}
        and isinstance(report_content, str)
        and bool(report_content.strip())
    )
    analytics = (
        build_analytics_payload(agent, config, thread_id)
        if is_report_result else None
    )
    if analytics is not None:
        atxt = format_analytics_as_text(analytics)
        if atxt:
            final_text = final_text + "\n\n" + atxt
    rdetails = build_retrieval_details(result)
    save_text = append_retrieval_marker(final_text, rdetails)
    database_ops.save_chat_message(thread_id, "assistant", save_text, user_id)
    if user_id is not None and is_report_result:
        try:
            database_ops.save_report(
                thread_id=thread_id,
                user_id=user_id,
                report_content=report_content, # type: ignore
                analytics=analytics,
                retrieval_details=(
                    {
                        str(key): make_json_safe(value)
                        for key, value in rdetails.items()
                    }
                    if isinstance(rdetails, dict) and rdetails
                    else None
                ),
                critic_score=result.get("critic_quality_score"),
                report_approved=result.get("report_approved"),
                revision_count=result.get("revision_count", 0) or 0,
                quality_target_met=result.get("quality_target_met"),
            )
        except Exception as exc:
            print(f"[REPORT SAVE] failed: {exc}")
    run.publish({"token": final_text})
    if rdetails is not None:
        run.publish({
            "retrieval_details": make_json_safe(rdetails)
        })
@app.post("/resume")
async def resume(
    request: Request,
    user=Depends(get_current_user),
):
    try:
        rd = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON."}, status_code=400)
    if not isinstance(rd, dict):
        return JSONResponse(
            {"error": "JSON body must be an object."},
            status_code=400,
        )
    thread_id = rd.get("thread_id")
    model = rd.get("model")
    resume_value = rd.get("resume_value")
    request_id = rd.get("request_id")
    if not isinstance(thread_id, str) or not thread_id.strip():
        return JSONResponse({"error": "Thread ID required."}, status_code=400)
    thread_id = thread_id.strip()
    if model is not None and not isinstance(model, str):
        return JSONResponse({"error": "model must be a string."}, status_code=400)
    if not isinstance(request_id, str) or not request_id.strip():
        return JSONResponse({"error": "request_id is required."}, status_code=400)
    request_id = request_id.strip()
    if not database_ops.thread_owned_by(thread_id, user.id):
        return JSONResponse({"error": "Thread not found."}, status_code=404)
    fingerprint = (user.id, thread_id, model, resume_value)
    record, start_worker, registry_error = _RUN_COORDINATOR.reserve_resume(
        request_id, thread_id, fingerprint
    )
    if registry_error:
        return JSONResponse({"error": registry_error}, status_code=409)
    if record is None:
        return JSONResponse(
            {"error": "Could not create resume run."},
            status_code=409,
        )
    if start_worker:
        def resume_worker():
            reserved_thread = True
            try:
                print(f"[RUN] started thread={thread_id} (resume)")
                perform_resume(
                    thread_id, model, resume_value, record,
                    user_id=user.id,
                )
            except Exception as exc:
                print(f"[RESUME ERROR] {exc}")
                import traceback
                traceback.print_exc()
                record.publish({"error": str(exc)})
            finally:
                if reserved_thread:
                    mark_run_finished(thread_id)
                clear_pause(thread_id)
                try:
                    reset_query_expansion_count()
                except Exception:
                    pass
                if not record.done:
                    record.publish({"done": True})
                    record.finish()
        threading.Thread(target=resume_worker, daemon=True).start()
    return StreamingResponse(
        stream_saved_run(record, after=0),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
@app.get("/resume/reconnect/{request_id}")
async def reconnect_resume(
    request_id: str,
    after: int = 0,
    user=Depends(get_current_user),
):
    record = _RUN_COORDINATOR.get_resume_run(request_id)
    if record is None or not database_ops.thread_owned_by(record.thread_id, user.id):
        return JSONResponse(
            {"error": "This resume run is no longer available."},
            status_code=404,
        )
    return StreamingResponse(
        stream_saved_run(record, after=max(0, after)),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
@app.post("/export-report")
async def export_report(
    request: Request,
    user=Depends(get_current_user),
):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON."}, status_code=400)
    if not isinstance(data, dict):
        return JSONResponse(
            {"error": "JSON body must be an object."},
            status_code=400,
        )
    thread_id = data.get("thread_id", "default")
    fmt = data.get("file_format", "md").lower().strip()
    model = data.get("model", "nvidia/nemotron-3.5-super-vl:free")
    if not database_ops.thread_owned_by(thread_id, user.id):
        return JSONResponse({"error": "Thread not found."}, status_code=404)
    if fmt not in ["md", "latex"]:
        return JSONResponse({"error": "Choose md or latex."}, status_code=400)
    try:
        agent = get_agent(model)
        config = get_graph_config(thread_id)
        snap = await asyncio.to_thread(get_graph_snapshot, agent, config)
        report = None
        if snap is not None and snap.values:
            report = (
                snap.values.get("report_content")
                or snap.values.get("report")
            )
        if not isinstance(report, str) or not report.strip():
            latest = database_ops.reports_for_thread(thread_id, user.id)
            if latest:
                report = latest[0].report_content
        if not isinstance(report, str) or not report.strip():
            return JSONResponse(
                {"error": "No report available."},
                status_code=404,
            )
        ext = "md" if fmt == "md" else "tex"
        fd, fp = tempfile.mkstemp(suffix=f".{ext}")
        os.close(fd)
        Path(fp).write_text(report, encoding="utf-8")
        return FileResponse(
            path=fp,
            filename=f"research_report.{ext}",
            media_type="text/plain",
            background=BackgroundTask(os.remove, fp),
        )
    except Exception as e:
        print(f"[EXPORT-REPORT ERROR] {e}")
        return JSONResponse({"error": str(e)}, status_code=500)
@app.post("/export-conversation")
async def export_conversation(
    request: Request,
    user=Depends(get_current_user),
):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON."}, status_code=400)
    if not isinstance(data, dict):
        return JSONResponse(
            {"error": "JSON body must be an object."},
            status_code=400,
        )
    thread_id = data.get("thread_id", "default")
    fmt = data.get("file_format", "md").lower().strip()
    if not database_ops.thread_owned_by(thread_id, user.id):
        return JSONResponse({"error": "Thread not found."}, status_code=404)
    if fmt not in ["md", "latex"]:
        return JSONResponse({"error": "Choose md or latex."}, status_code=400)
    try:
        msgs = database_ops.get_chat_history(thread_id, user.id)
        if not msgs:
            return JSONResponse(
                {"error": "No conversation found."},
                status_code=404,
            )
        marker_re = re.compile(MARKER_REGEX)
        if fmt == "md":
            parts = ["# Conversation\n"]
            for m in msgs:
                role = m.role.capitalize()
                content = marker_re.sub("", str(m.content or "")).strip()
                parts.append(f"\n## {role}\n\n{content}\n")
            content_out = "\n".join(parts)
            ext = "md"
        else:
            parts = ["\\documentclass{article}", "\\begin{document}"]
            for m in msgs:
                role = m.role.capitalize()
                content = marker_re.sub("", str(m.content or "")).strip()
                content = (
                    content.replace("&", "\\&")
                    .replace("_", "\\_")
                    .replace("#", "\\#")
                    .replace("%", "\\%")
                    .replace("$", "\\$")
                )
                parts.append(f"\\section*{{{role}}}\n{content}\n")
            parts.append("\\end{document}")
            content_out = "\n".join(parts)
            ext = "tex"
        fd, fp = tempfile.mkstemp(suffix=f".{ext}")
        os.close(fd)
        Path(fp).write_text(content_out, encoding="utf-8")
        return FileResponse(
            path=fp,
            filename=f"conversation.{ext}",
            media_type="text/plain",
            background=BackgroundTask(os.remove, fp),
        )
    except Exception as e:
        print(f"[EXPORT-CONV ERROR] {e}")
        return JSONResponse({"error": str(e)}, status_code=500)
if __name__ == "__main__":
    host = os.getenv("APP_HOST", "127.0.0.1")
    port = int(os.getenv("APP_PORT", "8000"))
    uvicorn.run("backend.app:app", host=host, port=port, reload=True)
