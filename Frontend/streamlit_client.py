import json
import time
import uuid
import requests
from typing import Generator


class AuthExpired(Exception):
    """Raised when the backend returns 401."""

    def get_message(self) -> str:
        """Return a user-facing message for an expired or invalid session."""
        return "Your session has expired or is no longer valid. Please sign in again."


class ResearchlyClient:
    def __init__(self, base_url="http://127.0.0.1:8000", token=None):
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._max_retries = 8
        self._retry_delays = (1, 2, 3, 4, 5, 5, 5, 5)

    @property
    def base_url(self):
        return self._base_url

    @property
    def token(self):
        return self._token

    @property
    def max_retries(self):
        return self._max_retries

    @property
    def retry_delays(self):
        return self._retry_delays

    # ── auth helpers ──────────────────────────────────────────
    def _headers(self):
        if self._token:
            return {"Authorization": f"Bearer {self._token}"}
        return {}

    def set_token(self, token):
        self._token = token

    @staticmethod
    def _is_unauthorized(r):
        return r.status_code == 401

    @staticmethod
    def _error_body(r):
        try:
            body = r.json()
        except Exception:
            body = {}
        msg = body.get("detail") or body.get("error") or f"HTTP {r.status_code}"
        return {"error": msg}

    # ── auth methods ──────────────────────────────────────────
    def signup_request(self, email, password, name=None):
        try:
            r = requests.post(
                f"{self.base_url}/auth/signup",
                json={"email": email, "password": password, "name": name},
                timeout=15,
            )
            if r.status_code >= 400:
                return self._error_body(r)
            return r.json()
        except Exception as e:
            return {"error": str(e)}

    def login_request(self, email, password):
        try:
            r = requests.post(
                f"{self.base_url}/auth/login",
                json={"email": email, "password": password},
                timeout=15,
            )
            if r.status_code >= 400:
                return self._error_body(r)
            return r.json()
        except Exception as e:
            return {"error": str(e)}

    def me(self):
        r = requests.get(
            f"{self.base_url}/auth/me",
            headers=self._headers(),
            timeout=15,
        )
        if self._is_unauthorized(r):
            raise AuthExpired("Token expired or invalid")
        r.raise_for_status()
        return r.json()

    # ── report methods ────────────────────────────────────────
    def list_reports(self, approved_only=False, min_critic_score=None, limit=200):
        try:
            params = {"limit": limit}
            if approved_only:
                params["approved_only"] = "true" # type: ignore
            if min_critic_score is not None:
                params["min_critic_score"] = min_critic_score
            r = requests.get(
                f"{self.base_url}/reports",
                params=params,
                headers=self._headers(),
                timeout=15,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            r.raise_for_status()
            return r.json().get("reports", [])
        except AuthExpired:
            raise
        except Exception:
            return []

    def get_report(self, report_id):
        try:
            r = requests.get(
                f"{self.base_url}/reports/{report_id}",
                headers=self._headers(),
                timeout=15,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            if not r.ok:
                return None
            return r.json().get("report")
        except AuthExpired:
            raise
        except Exception:
            return None

    def reports_for_thread(self, thread_id):
        try:
            r = requests.get(
                f"{self.base_url}/reports/by-thread/{thread_id}",
                headers=self._headers(),
                timeout=15,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            if not r.ok:
                return []
            return r.json().get("reports", [])
        except AuthExpired:
            raise
        except Exception:
            return []

    # ── existing methods (with headers + 401 → AuthExpired) ──
    def list_conversations(self):
        try:
            r = requests.get(
                f"{self.base_url}/conversations",
                headers=self._headers(),
                timeout=15,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            r.raise_for_status()
            return r.json().get("conversations", [])
        except AuthExpired:
            raise
        except Exception:
            return []

    def get_history(self, thread_id):
        try:
            r = requests.get(
                f"{self.base_url}/history/{thread_id}",
                headers=self._headers(),
                timeout=15,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            r.raise_for_status()
            return r.json().get("messages", [])
        except AuthExpired:
            raise
        except Exception:
            return []

    def list_documents(self, thread_id, model):
        try:
            r = requests.get(
                f"{self.base_url}/documents/{thread_id}",
                params={"model": model},
                headers=self._headers(),
                timeout=15,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            r.raise_for_status()
            return r.json().get("documents", [])
        except AuthExpired:
            raise
        except Exception:
            return []

    def upload_document(self, thread_id, filename, data, model="nvidia/nemotron-3.5-super-vl:free"):
        try:
            r = requests.post(
                f"{self.base_url}/upload",
                files={"file": (filename, data)},
                data={"thread_id": thread_id, "model": model},
                headers=self._headers(),
                timeout=120,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            return r.json()
        except AuthExpired:
            raise
        except Exception as e:
            return {"success": False, "message": str(e)}

    @staticmethod
    def _read_sse(response, last_event_id):
        buffer = ""
        for chunk in response.iter_content(chunk_size=1024):
            if not chunk:
                continue
            buffer += chunk.decode("utf-8", errors="replace")
            buffer = buffer.replace("\r\n", "\n").replace("\r", "\n")
            while "\n\n" in buffer:
                block, buffer = buffer.split("\n\n", 1)
                event_id = None
                data_lines = []
                for line in block.split("\n"):
                    if line.startswith("id:"):
                        event_id = line[3:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                if not data_lines:
                    continue
                raw = "\n".join(data_lines).strip()
                if not raw or raw == "[DONE]":
                    continue
                if event_id is not None:
                    try:
                        number = int(event_id)
                        if number <= last_event_id:
                            continue
                        last_event_id = number
                    except (TypeError, ValueError):
                        pass
                try:
                    yield json.loads(raw), last_event_id
                except json.JSONDecodeError:
                    continue

    def stream_chat(self, thread_id, message, model):
        request_id = str(uuid.uuid4())
        last_event_id = 0
        retry_count = 0
        reconnect = False
        payload = {
            "request_id": request_id,
            "message": message,
            "thread_id": thread_id,
            "model": model,
        }
        while retry_count <= self.max_retries:
            try:
                if reconnect:
                    response = requests.get(
                        f"{self.base_url}/chat/reconnect/{request_id}",
                        params={"after": last_event_id},
                        headers=self._headers(),
                        stream=True,
                        timeout=(15, 45),
                    )
                else:
                    response = requests.post(
                        f"{self.base_url}/chat/stream",
                        json=payload,
                        headers=self._headers(),
                        stream=True,
                        timeout=(15, 45),
                    )
                if response.status_code == 401:
                    response.close()
                    raise AuthExpired("Token expired or invalid")
                with response as r:
                    if r.status_code in (400, 404, 409):
                        try:
                            error = r.json().get("error", f"HTTP {r.status_code}")
                        except Exception:
                            error = f"HTTP {r.status_code}"
                        yield {"error": error}
                        return
                    r.raise_for_status()
                    reconnect = True
                    for event, last_event_id in self._read_sse(r, last_event_id):
                        retry_count = 0
                        yield event
                        if event.get("done") is True:
                            return
            except AuthExpired:
                raise
            except (requests.Timeout, requests.ConnectionError, requests.RequestException) as e:
                retry_count += 1
                if retry_count > self.max_retries:
                    yield {"error": "Connection was lost. The workflow was not restarted. Please reconnect and check the conversation history."}
                    return
                delay = self.retry_delays[min(retry_count - 1, len(self.retry_delays) - 1)]
                print(f"[CLIENT] reconnect {retry_count}/{self.max_retries} after {delay}s: {e}")
                time.sleep(delay)
            except Exception as e:
                yield {"error": str(e)}
                return

    def stream_resume(self, thread_id, model, resume_value=None):
        request_id = str(uuid.uuid4())
        last_event_id = 0
        retry_count = 0
        reconnect = False
        payload = {
            "request_id": request_id,
            "thread_id": thread_id,
            "model": model,
            "resume_value": resume_value,
        }
        while retry_count <= self.max_retries:
            try:
                if reconnect:
                    response = requests.get(
                        f"{self.base_url}/resume/reconnect/{request_id}",
                        params={"after": last_event_id},
                        headers=self._headers(),
                        stream=True,
                        timeout=(15, 45),
                    )
                else:
                    response = requests.post(
                        f"{self.base_url}/resume",
                        json=payload,
                        headers=self._headers(),
                        stream=True,
                        timeout=(15, 45),
                    )
                if response.status_code == 401:
                    response.close()
                    raise AuthExpired("Token expired or invalid")
                with response as r:
                    if r.status_code in (400, 404, 409):
                        try:
                            error = r.json().get("error", f"HTTP {r.status_code}")
                        except Exception:
                            error = f"HTTP {r.status_code}"
                        yield {"error": error}
                        return
                    r.raise_for_status()
                    reconnect = True
                    for event, last_event_id in self._read_sse(r, last_event_id):
                        retry_count = 0
                        yield event
                        if event.get("done") is True:
                            return
            except AuthExpired:
                raise
            except (requests.Timeout, requests.ConnectionError, requests.RequestException) as e:
                retry_count += 1
                if retry_count > self.max_retries:
                    yield {"error": "Connection was lost. The resume workflow was not restarted. Please reconnect and check the conversation history."}
                    return
                delay = self.retry_delays[min(retry_count - 1, len(self.retry_delays) - 1)]
                print(f"[CLIENT] resume reconnect {retry_count}/{self.max_retries} after {delay}s: {e}")
                time.sleep(delay)
            except Exception as e:
                yield {"error": str(e)}
                return

    def resume(self, thread_id, model, resume_value=None):
        resume_request_id = str(uuid.uuid4())
        payload = {
            "request_id": resume_request_id,
            "thread_id": thread_id,
            "model": model,
            "resume_value": resume_value,
        }
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.post(
                    f"{self.base_url}/resume",
                    json=payload,
                    headers=self._headers(),
                    timeout=(15, 600),
                )
                if self._is_unauthorized(r):
                    raise AuthExpired("Token expired or invalid")
                if r.status_code == 409:
                    return r.json()
                r.raise_for_status()
                if "text/event-stream" in (r.headers.get("Content-Type", "")):
                    merged = {}
                    for event, _ in self._read_sse(r, 0):
                        if event.get("token") is not None:
                            merged["answer"] = merged.get("answer", "") + event["token"]
                        if event.get("retrieval_details"):
                            merged["retrieval_details"] = event["retrieval_details"]
                        if event.get("status"):
                            merged["status"] = event["status"]
                        if event.get("message"):
                            merged["message"] = event["message"]
                        if event.get("papers") is not None:
                            merged["papers"] = event["papers"]
                        if event.get("error"):
                            merged["error"] = event["error"]
                        if event.get("done"):
                            break
                    return merged
                return r.json()
            except AuthExpired:
                raise
            except (requests.Timeout, requests.ConnectionError, requests.RequestException) as e:
                last_error = str(e)
                if attempt >= self.max_retries:
                    break
                delay = self.retry_delays[min(attempt, len(self.retry_delays) - 1)]
                print(f"[CLIENT] resume retry {attempt + 1}/{self.max_retries} after {delay}s: {e}")
                time.sleep(delay)
            except Exception as e:
                return {"error": str(e)}
        return {"error": f"Could not confirm the resume response. Last connection error: {last_error}"}

    def pause(self, thread_id):
        try:
            r = requests.post(
                f"{self.base_url}/pause",
                json={"thread_id": thread_id},
                headers=self._headers(),
                timeout=15,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            return r.json()
        except AuthExpired:
            raise
        except Exception as e:
            return {"success": False, "message": str(e)}

    def export_conversation(self, thread_id, model, file_format):
        try:
            r = requests.post(
                f"{self.base_url}/export-conversation",
                json={"thread_id": thread_id, "file_format": file_format, "model": model},
                headers=self._headers(),
                timeout=60,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            if not r.ok:
                return None
            ext = "md" if file_format == "md" else "tex"
            return r.content, f"conversation.{ext}"
        except AuthExpired:
            raise
        except Exception:
            return None

    def export_report(self, thread_id, model, file_format):
        try:
            r = requests.post(
                f"{self.base_url}/export-report",
                json={"thread_id": thread_id, "file_format": file_format, "model": model},
                headers=self._headers(),
                timeout=60,
            )
            if self._is_unauthorized(r):
                raise AuthExpired("Token expired or invalid")
            if not r.ok:
                return None
            ext = "md" if file_format == "md" else "tex"
            return r.content, f"research_report.{ext}"
        except AuthExpired:
            raise
        except Exception:
            return None
