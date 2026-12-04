from dotenv import load_dotenv

import asyncio
import os
import certifi
import tempfile
import queue
import threading
import json
import re
import uuid

from pathlib import Path
from starlette.background import BackgroundTask

load_dotenv(override=True)
print(f"[ENV] key_prefix={os.getenv('OPENROUTER_API_KEY', '<missing>')[:12]}  cwd={os.getcwd()}")
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import uvicorn

from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.templating import Jinja2Templates

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agents import get_agent, request_pause, clear_pause

from Database import (
    init_db,
    save_chat_message,
    get_chat_history,
    create_or_update_conversation,
    list_conversations,
)

from Rag import add_document_to_rag

from query_expansion import (
    set_current_thread_id,
    reset_query_expansion_count,
)


app = FastAPI()
templates = Jinja2Templates(directory="Templates")

Path("uploads").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

init_db()


ACTIVE_RUNS = set()
ACTIVE_RUNS_LOCK = threading.Lock()

MARKER_REGEX = r"\n*<!--RETRIEVAL_JSON:[\s\S]*?-->\s*$"


def mark_run_started(thread_id):
    with ACTIVE_RUNS_LOCK:
        ACTIVE_RUNS.add(thread_id)
    print(f"[RUN] started  thread={thread_id}")


def mark_run_finished(thread_id):
    with ACTIVE_RUNS_LOCK:
        ACTIVE_RUNS.discard(thread_id)
    print(f"[RUN] finished thread={thread_id}")


def is_run_active(thread_id):
    with ACTIVE_RUNS_LOCK:
        return thread_id in ACTIVE_RUNS


# =========================================================
# GRAPH HELPERS (version-proof interrupt detection)
# =========================================================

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
        return {"type": "pause", "thread_id": vals.get("thread_id"),
                "node": nxt[0] if nxt else ""}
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
    """
    Extract the final user-facing text. NEVER returns a HumanMessage.
    Priority: report_content/report → answer → last non-human message.
    """
    if not isinstance(state, dict):
        return ""

    current_agent = str(state.get("current_agent", ""))
    print(f"[EXTRACT] current_agent={current_agent!r}")

    if current_agent in {"writer_agent", "critic_agent"}:
        for key in ("report_content", "report"):
            v = state.get(key)
            if isinstance(v, str) and v.strip():
                print(f"[EXTRACT] using {key} (from {current_agent})")
                return v.strip()

    ans = state.get("answer")
    if isinstance(ans, str) and ans.strip():
        print("[EXTRACT] using state['answer']")
        return ans.strip()

    for key in ("report_content", "report"):
        v = state.get(key)
        if isinstance(v, str) and v.strip():
            print(f"[EXTRACT] using {key} (fallback)")
            return v.strip()

    messages = state.get("messages") or []
    print(f"[EXTRACT] no answer/report; scanning {len(messages)} message(s)")
    for msg in reversed(messages):
        role = _msg_role(msg)
        content = _msg_content(msg)
        if role in {"human", "user", "humanmessage"}:
            print(f"[EXTRACT] skipping human message role={role!r}")
            continue
        if isinstance(content, str) and content.strip():
            print(f"[EXTRACT] using message role={role!r}")
            return content.strip()

    print("[EXTRACT] nothing extractable")
    return ""


# =========================================================
# TEXT FORMATTERS
# =========================================================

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
        pdf = md.get("pdf_url") or md.get("extraction_pdf_url") or md.get("citation_pdf_url")
        if isinstance(authors, list):
            authors = ", ".join(str(a) for a in authors if a)

        lines.append(f"**{num}. {title}**")
        parts = []
        if authors: parts.append(f"Authors: {authors}")
        if year: parts.append(f"Year: {year}")
        if journal: parts.append(f"Journal: {journal}")
        if rel is not None:
            try: parts.append(f"Relevance: {float(rel):.4f}")
            except (TypeError, ValueError): parts.append(f"Relevance: {rel}")
        if parts: lines.append("   " + " | ".join(parts))
        if doi: lines.append(f"   DOI: {doi}")
        if pdf: lines.append(f"   PDF: {pdf}")
        lines.append("")

    lines.append("---")
    lines.append("Examples:")
    lines.append('  - "Select 1, 3, and 5"')
    lines.append('  - "All papers"')
    lines.append('  - "All except paper 2"')
    lines.append('  - "Search for more papers"')
    lines.append("  - Or just ask a question about the papers")
    return "\n".join(lines)


def format_analytics_as_text(analytics):
    if not isinstance(analytics, dict):
        return ""
    lines = []
    rag = analytics.get("academic_rag_statistics") or {}

    if rag:
        lines.extend(["", "---", "", "**Research Workflow Analytics**", ""])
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
            try: lines.append(f"**RAG quality score:** {float(quality):.2f}/10")
            except (TypeError, ValueError): pass
        chunks_avg = rag.get("chunks_avg") or analytics.get("chunks_avg")
        if chunks_avg is not None:
            try:
                lines.append(f"**Avg normalized chunk score:** {float(chunks_avg):.4f}")
            except (TypeError, ValueError): pass
        if rag.get("original_query"):
            lines.append(f"**Original query:** {rag['original_query']}")
        if rag.get("query") and rag.get("query") != rag.get("original_query"):
            lines.append(f"**Expanded query:** {rag['query']}")

    selected = analytics.get("selected_papers") or []
    processed = analytics.get("processed_papers") or []
    source = selected if selected else processed
    ingested = analytics.get("ingested_paper_chunks") or {}

    if source:
        lines.extend(["", "**Papers used:**"])
        for i, p in enumerate(source, start=1):
            if not isinstance(p, dict): continue
            md = p.get("metadata") or p
            title = md.get("title", "Untitled")
            year = md.get("year", "")
            oa = md.get("relevance_score") or p.get("openalex_relevance_score")
            doi = str(md.get("doi") or "").strip().lower()
            for prefix in ("https://doi.org/","http://doi.org/","https://dx.doi.org/","http://dx.doi.org/","doi:"):
                if doi.startswith(prefix): doi = doi[len(prefix):]; break
            doi = doi.rstrip("/")
            sid = f"doi:{doi}" if doi else ""
            if not sid and md.get("openalex_id"):
                sid = f"openalex:{str(md['openalex_id']).strip()}"
            cg = ingested.get(sid) if sid else None
            entry = f"{i}. **{title}**"
            if year: entry += f" ({year})"
            if oa is not None:
                try: entry += f" · OpenAlex {float(oa):.3f}"
                except (TypeError, ValueError): pass
            if cg: entry += f" · {cg} chunks"
            lines.append(entry)

    ev = analytics.get("critic_evaluation") or {}
    weighted = ev.get("weighted_score") or analytics.get("critic_quality_score")
    threshold = ev.get("approval_threshold")
    approved = ev.get("report_approved")
    if approved is None: approved = analytics.get("report_approved")
    rev = ev.get("revision_count", analytics.get("revision_count", 0))
    max_r = ev.get("max_retries", analytics.get("max_retries"))

    if weighted is not None or approved is not None:
        lines.extend(["", "**Critic evaluation:**"])
        if weighted is not None:
            try:
                s = f"- Weighted score: {float(weighted):.4f}"
                if threshold is not None:
                    try: s += f" (threshold {float(threshold):.2f})"
                    except (TypeError, ValueError): pass
                lines.append(s)
            except (TypeError, ValueError): pass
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
            if not isinstance(issue, dict): continue
            sev = issue.get("severity", "")
            sec = issue.get("section", "")
            claim = issue.get("problematic_claim", "")
            claim = (claim[:180] + "...") if len(claim) > 180 else claim
            pre = f"[{sev}] " if sev else ""
            sec_s = f"({sec}) " if sec else ""
            lines.append(f"{i}. {pre}{sec_s}{claim}")

    return "\n".join(lines)


# =========================================================
# RETRIEVAL DETAILS + MARKER
# =========================================================

def build_retrieval_details(state):
    if not isinstance(state, dict):
        return None
    chunks = state.get("retrieved_chunks") or []
    if not chunks:
        return None

    papers_by_id = {}
    for chunk in chunks:
        if not isinstance(chunk, dict): continue
        md = chunk.get("metadata") or {}
        pm = md.get("paper_metadata") or {}
        pid = (
            md.get("paper_id") or pm.get("paper_id") or pm.get("openalex_id")
            or pm.get("doi") or pm.get("title") or "unknown"
        )
        pid = str(pid)
        if pid not in papers_by_id:
            src = (
                md.get("source") or pm.get("extraction_pdf_url")
                or pm.get("source_url") or pm.get("citation_pdf_url")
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
            rag.get("original_query") or state.get("original_query")
            or state.get("query") or ""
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


# =========================================================
# ANALYTICS PAYLOAD
# =========================================================

def make_json_safe(value):
    if value is None: return None
    if isinstance(value, (str, int, float, bool)): return value
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(v) for v in value]
    if isinstance(value, Path): return str(value)
    if hasattr(value, "model_dump"):
        try: return make_json_safe(value.model_dump())
        except Exception: pass
    if hasattr(value, "dict"):
        try: return make_json_safe(value.dict())
        except Exception: pass
    return str(value)


def build_analytics_payload(agent, config, thread_id):
    try:
        snap = agent.get_state(config)
        if snap is None: return None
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
    if not isinstance(state, dict): return []
    research = state.get("research_papers") or []
    selected = state.get("selected_papers") or []
    def _id(p):
        m = p.get("metadata") or p
        return (m.get("openalex_id") or m.get("doi") or str(m.get("title", "")).lower())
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


# =========================================================
# ROUTES
# =========================================================

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.get("/conversations")
async def conversations():
    items = list_conversations()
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
async def history(thread_id: str):
    msgs = get_chat_history(thread_id)
    return {"messages": [{"role": m.role, "content": m.content} for m in msgs]}


@app.get("/documents/{thread_id}")
async def list_documents(thread_id: str, model: str = None):
    try:
        agent = get_agent(model)
        config = get_graph_config(thread_id)
        snap = agent.get_state(config)
        if snap is None:
            return {"documents": []}
        s = snap.values or {}
        docs = (s.get("processed_documents") or s.get("uploaded_documents") or [])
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
):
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
        create_or_update_conversation(thread_id, "Uploaded document")
        result = add_document_to_rag(file_path=file_path, thread_id=thread_id)
        chunks = result.get("chunks", 0) if isinstance(result, dict) else 0
        print(f"[UPLOAD] indexed {chunks} chunks")

        try:
            agent = get_agent(model)
            config = get_graph_config(thread_id)
            existing_docs = []
            try:
                snap = agent.get_state(config)
                if snap and snap.values:
                    existing_docs = list(snap.values.get("uploaded_documents") or [])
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
                print(f"[UPLOAD] state updated, docs now={len(existing_docs) + 1}")
            except Exception as e:
                print(f"[UPLOAD] state update failed: {e}")
        except Exception as e:
            print(f"[UPLOAD] graph update error: {e}")

        save_chat_message(thread_id, "user", f"📎 Uploaded {filename}")
        save_chat_message(
            thread_id, "assistant",
            f"✅ Uploaded **{filename}** — {chunks} chunks created.",
        )

        return JSONResponse({
            "success": True,
            "message": f"Uploaded {filename} and created {chunks} chunks.",
            "chunks": chunks,
        })

    except Exception as e:
        print(f"[UPLOAD ERROR] {e}")
        return JSONResponse({"success": False, "message": str(e)}, status_code=500)


# =========================================================
# CHAT STREAM
# =========================================================

@app.post("/chat/stream")
async def chat_stream(request: Request):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    user_message = data.get("message", "")
    thread_id = data.get("thread_id", "default")
    selected_model = data.get("model", "nvidia/nemotron-3.5-super-vl:free")

    if not isinstance(user_message, str) or not user_message.strip():
        return JSONResponse({"error": "Message is required."}, status_code=400)

    if is_run_active(thread_id):
        return JSONResponse(
            {"error": "A workflow is already running."},
            status_code=409,
        )

    print(f"\n================ /chat/stream ================")
    print(f"[CHAT] thread={thread_id}  model={selected_model}")
    print(f"[CHAT] message={user_message!r}")

    agent = get_agent(selected_model)
    create_or_update_conversation(thread_id, user_message)
    save_chat_message(thread_id, "user", user_message)

    config = get_graph_config(thread_id)

    async def event_generator():
        events = queue.Queue()

        def run_agent():
            mark_run_started(thread_id)
            try:
                set_current_thread_id(thread_id)
                reset_query_expansion_count()

                inputs = {
                    "thread_id": thread_id,
                    "user_message": user_message,
                    "messages": [HumanMessage(content=user_message)],
                }

                events.put(("node_event", {"node": "supervisor", "phase": "starting"}))

                try:
                    for chunk in agent.stream(
                        inputs, config=config, stream_mode="updates"
                    ):
                        if isinstance(chunk, dict):
                            for node_name in chunk.keys():
                                print(f"[STREAM] node completed: {node_name}")
                                events.put(
                                    ("node_event", {"node": node_name, "phase": "completed"})
                                )
                except Exception as stream_err:
                    print(f"[STREAM ERROR] {stream_err} — falling back to invoke")
                    try:
                        agent.invoke(inputs, config=config)
                    except Exception as inv_err:
                        print(f"[INVOKE ERROR] {inv_err}")

                snap = get_graph_snapshot(agent, config)
                result = snap.values if snap else {}

                dump_state_summary(result, tag=" post-stream")

                pending_nodes = _snapshot_pending_nodes(snap)
                payloads = _snapshot_interrupt_payloads(snap)
                print(f"[CHAT] pending_nodes={pending_nodes}")
                print(f"[CHAT] interrupt_payloads={len(payloads)}")
                interrupted = is_graph_interrupted(snap)
                print(f"[CHAT] interrupted={interrupted}")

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
                            "message": "Please tell me which papers you want to process.",
                            "papers": result.get("research_papers") or [],
                        }
                    itype = details.get("type") if details else None
                    print(f"[INTERRUPT] type={itype!r} thread={thread_id}")

                    if itype == "paper_selection":
                        papers = get_interrupt_papers(details)
                        if not papers:
                            papers = result.get("research_papers") or []
                        print(f"[INTERRUPT] paper_selection with {len(papers)} paper(s)")
                        txt = format_papers_as_text(papers)
                        save_chat_message(thread_id, "assistant", txt)
                        events.put(("paper_selection", {
                            "message": txt, "papers": papers,
                        }))
                    else:
                        msg = "Research workflow paused. Click Resume to continue."
                        save_chat_message(thread_id, "assistant", msg)
                        events.put(("paused", msg))
                    return

                if wf_status in {"freshness_no_papers", "freshness_failed"}:
                    fallback = (
                        result.get("error")
                        or extract_final_text(result)
                        or "The research search failed. Please try again."
                    )
                    save_chat_message(thread_id, "assistant", fallback)
                    events.put(("answer", fallback))
                    return

                final_answer = extract_final_text(result)
                if not final_answer:
                    state_err = result.get("error")
                    if isinstance(state_err, str) and state_err.strip():
                        print(f"[CHAT] surfacing state error: {state_err!r}")
                        final_answer = f"⚠️ {state_err}"
                    else:
                        print("[CHAT] WARNING: extract_final_text empty, "
                              "no error in state either")
                        final_answer = (
                            "The workflow finished, but no answer or report "
                            "content was returned. Check server logs."
                        )

                analytics = build_analytics_payload(agent, config, thread_id)
                if analytics is not None:
                    atxt = format_analytics_as_text(analytics)
                    if atxt:
                        final_answer = final_answer + "\n\n" + atxt

                details = build_retrieval_details(result)
                save_text = append_retrieval_marker(final_answer, details)
                save_chat_message(thread_id, "assistant", save_text)

                events.put(("answer", final_answer))

                if details is not None:
                    events.put(("retrieval_details", make_json_safe(details)))

                rejected = compute_rejected_papers(result)
                if rejected:
                    events.put(("rejected_papers", make_json_safe(rejected)))

            except Exception as e:
                print(f"[CHAT ERROR] {e}")
                import traceback
                traceback.print_exc()
                events.put(("error", str(e)))
            finally:
                mark_run_finished(thread_id)
                clear_pause(thread_id)
                try:
                    reset_query_expansion_count()
                except Exception:
                    pass
                events.put(("done", None))

        threading.Thread(target=run_agent, daemon=True).start()

        while True:
            try:
                etype, edata = await asyncio.to_thread(events.get, True, 10)
                if etype == "done":
                    break
                if etype == "answer":
                    yield sse_data({"token": edata})
                elif etype == "node_event":
                    yield sse_data({"node_event": edata})
                elif etype == "retrieval_details":
                    yield sse_data({"retrieval_details": edata})
                elif etype == "rejected_papers":
                    yield sse_data({"rejected_papers": edata})
                elif etype == "paper_selection":
                    yield sse_data({
                        "status": "awaiting_paper_selection",
                        "message": edata.get("message", ""),
                        "papers": edata.get("papers", []),
                    })
                elif etype == "paused":
                    yield sse_data({"status": "paused", "message": edata})
                elif etype == "error":
                    yield sse_data({"error": edata})
            except queue.Empty:
                yield sse_data({"status": "Processing..."})

        yield sse_data({"done": True})
        print("[CHAT] stream closed\n")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/pause")
async def pause_workflow(request: Request):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"success": False, "message": "Invalid JSON."}, status_code=400)
    thread_id = data.get("thread_id", "")
    if not thread_id:
        return JSONResponse({"success": False, "message": "Thread ID required."}, status_code=400)
    if not is_run_active(thread_id):
        return JSONResponse({"success": False, "message": "No active workflow."}, status_code=409)
    request_pause(thread_id)
    print(f"[PAUSE] requested for {thread_id}")
    return {"success": True, "message": "Pause requested."}


@app.post("/resume")
async def resume(request: Request):
    try:
        rd = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON."}, status_code=400)

    thread_id = rd.get("thread_id")
    model = rd.get("model")
    resume_value = rd.get("resume_value")

    if not thread_id:
        return JSONResponse({"error": "Thread ID required."}, status_code=400)
    if is_run_active(thread_id):
        return JSONResponse({"error": "Already running."}, status_code=409)

    print(f"\n================ /resume ================")
    print(f"[RESUME] thread={thread_id}  model={model}")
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
        print("[RESUME] synthesized paper_selection from workflow_status")

    if details is None:
        return JSONResponse({"error": "No interrupted workflow."}, status_code=409)

    itype = details.get("type")
    print(f"[RESUME] interrupt type={itype!r}")

    if itype == "paper_selection":
        if not isinstance(resume_value, str) or not resume_value.strip():
            papers = get_interrupt_papers(details)
            if not papers:
                papers = state_vals.get("research_papers") or []
            txt = format_papers_as_text(papers)
            return JSONResponse({
                "status": "awaiting_paper_selection",
                "awaiting_paper_selection": True,
                "message": txt,
                "papers": papers,
            }, status_code=200)
        resume_val = resume_value.strip()
    elif itype == "pause":
        resume_val = True
    else:
        return JSONResponse({"error": f"Unsupported interrupt: {itype}"}, status_code=400)

    if itype == "paper_selection":
        save_chat_message(thread_id, "user", resume_val)

    clear_pause(thread_id)
    mark_run_started(thread_id)

    try:
        def cont():
            set_current_thread_id(thread_id)
            reset_query_expansion_count()
            print(f"[RESUME] invoking Command(resume={resume_val!r})")
            return agent.invoke(Command(resume=resume_val), config=config)

        await asyncio.to_thread(cont)

        snap2 = get_graph_snapshot(agent, config)
        result = snap2.values if snap2 else {}
        dump_state_summary(result, tag=" post-resume")

        pending_nodes2 = _snapshot_pending_nodes(snap2)
        print(f"[RESUME] pending_nodes(after)={pending_nodes2}")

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
                save_chat_message(thread_id, "assistant", txt)
                return JSONResponse({
                    "status": "awaiting_paper_selection",
                    "awaiting_paper_selection": True,
                    "message": txt,
                    "papers": papers,
                }, status_code=200)
            msg = "Research workflow paused."
            save_chat_message(thread_id, "assistant", msg)
            return JSONResponse(
                {"status": "paused", "paused": True, "message": msg},
                status_code=200,
            )

        final_text = extract_final_text(result) or "Workflow completed."

        analytics = build_analytics_payload(agent, config, thread_id)
        if analytics is not None:
            atxt = format_analytics_as_text(analytics)
            if atxt:
                final_text = final_text + "\n\n" + atxt

        rdetails = build_retrieval_details(result)
        save_text = append_retrieval_marker(final_text, rdetails)
        save_chat_message(thread_id, "assistant", save_text)

        resp = {"status": "completed", "paused": False, "answer": final_text}
        if rdetails is not None:
            resp["retrieval_details"] = make_json_safe(rdetails)
        return JSONResponse(resp, status_code=200)

    except Exception as e:
        print(f"[RESUME ERROR] {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        mark_run_finished(thread_id)
        clear_pause(thread_id)
        try: reset_query_expansion_count()
        except Exception: pass


# =========================================================
# EXPORT
# =========================================================

@app.post("/export-report")
async def export_report(request: Request):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON."}, status_code=400)

    thread_id = data.get("thread_id", "default")
    fmt = data.get("file_format", "md").lower().strip()
    model = data.get("model", "nvidia/nemotron-3.5-super-vl:free")

    if fmt not in ["md", "latex"]:
        return JSONResponse({"error": "Choose md or latex."}, status_code=400)

    try:
        agent = get_agent(model)
        config = get_graph_config(thread_id)
        snap = await asyncio.to_thread(get_graph_snapshot, agent, config)
        if snap is None or not snap.values:
            return JSONResponse({"error": "No saved state."}, status_code=404)
        report = snap.values.get("report_content") or snap.values.get("report")
        if not isinstance(report, str) or not report.strip():
            return JSONResponse({"error": "No report available."}, status_code=404)

        ext = "md" if fmt == "md" else "tex"
        fd, fp = tempfile.mkstemp(suffix=f".{ext}")
        os.close(fd)
        Path(fp).write_text(report, encoding="utf-8")
        return FileResponse(
            path=fp, filename=f"research_report.{ext}",
            media_type="text/plain",
            background=BackgroundTask(os.remove, fp),
        )
    except Exception as e:
        print(f"[EXPORT-REPORT ERROR] {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/export-conversation")
async def export_conversation(request: Request):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON."}, status_code=400)

    thread_id = data.get("thread_id", "default")
    fmt = data.get("file_format", "md").lower().strip()

    if fmt not in ["md", "latex"]:
        return JSONResponse({"error": "Choose md or latex."}, status_code=400)

    try:
        msgs = get_chat_history(thread_id)
        if not msgs:
            return JSONResponse({"error": "No conversation found."}, status_code=404)

        marker_re = re.compile(MARKER_REGEX)

        if fmt == "md":
            parts = ["# Conversation\n"]
            for m in msgs:
                role = m.role.capitalize()
                content = marker_re.sub("", m.content or "").strip()
                parts.append(f"\n## {role}\n\n{content}\n")
            content_out = "\n".join(parts)
            ext = "md"
        else:
            parts = ["\\documentclass{article}", "\\begin{document}"]
            for m in msgs:
                role = m.role.capitalize()
                content = marker_re.sub("", m.content or "").strip()
                content = (
                    content.replace("&", "\\&").replace("_", "\\_")
                    .replace("#", "\\#").replace("%", "\\%")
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
            path=fp, filename=f"conversation.{ext}",
            media_type="text/plain",
            background=BackgroundTask(os.remove, fp),
        )

    except Exception as e:
        print(f"[EXPORT-CONV ERROR] {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    host = os.getenv("APP_HOST", "127.0.0.1")
    port = int(os.getenv("APP_PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=True)