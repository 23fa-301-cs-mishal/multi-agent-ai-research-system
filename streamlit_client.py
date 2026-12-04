import json
import requests
from typing import Generator


class BappyClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")

    def list_conversations(self) -> list:
        try:
            r = requests.get(f"{self.base_url}/conversations", timeout=15)
            r.raise_for_status()
            return r.json().get("conversations", [])
        except Exception:
            return []

    def get_history(self, thread_id: str) -> list:
        try:
            r = requests.get(
                f"{self.base_url}/history/{thread_id}", timeout=15
            )
            r.raise_for_status()
            return r.json().get("messages", [])
        except Exception:
            return []

    def list_documents(self, thread_id: str, model: str) -> list:
        try:
            r = requests.get(
                f"{self.base_url}/documents/{thread_id}",
                params={"model": model},
                timeout=15,
            )
            r.raise_for_status()
            return r.json().get("documents", [])
        except Exception:
            return []

    def upload_document(
        self,
        thread_id: str,
        filename: str,
        data: bytes,
        model: str = "nvidia/nemotron-3.5-super-vl:free",
    ) -> dict:
        try:
            r = requests.post(
                f"{self.base_url}/upload",
                files={"file": (filename, data)},
                data={"thread_id": thread_id, "model": model},
                timeout=120,
            )
            return r.json()
        except Exception as e:
            return {"success": False, "message": str(e)}

    def stream_chat(
        self, thread_id, message, model
    ) -> Generator[dict, None, None]:
        try:
            with requests.post(
                f"{self.base_url}/chat/stream",
                json={
                    "message": message,
                    "thread_id": thread_id,
                    "model": model,
                },
                stream=True,
                timeout=(15, 600),
            ) as r:
                if not r.ok:
                    try:
                        err = r.json()
                        yield {"error": err.get("error") or str(err)}
                    except Exception:
                        yield {"error": f"HTTP {r.status_code}"}
                    return

                buffer = ""
                for chunk in r.iter_content(chunk_size=1024):
                    if not chunk:
                        continue
                    buffer += chunk.decode("utf-8", errors="replace")
                    parts = buffer.split("\n\n")
                    buffer = parts.pop() or ""
                    for part in parts:
                        lines = [
                            ln for ln in part.splitlines()
                            if ln.strip().startswith("data:")
                        ]
                        if not lines:
                            continue
                        raw = "\n".join(
                            ln.replace("data:", "", 1).strip()
                            for ln in lines
                        ).strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            yield json.loads(raw)
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            yield {"error": str(e)}

    def resume(self, thread_id, model, resume_value=None) -> dict:
        try:
            r = requests.post(
                f"{self.base_url}/resume",
                json={
                    "thread_id": thread_id,
                    "model": model,
                    "resume_value": resume_value,
                },
                timeout=600,
            )
            return r.json()
        except Exception as e:
            return {"error": str(e)}

    def pause(self, thread_id) -> dict:
        try:
            r = requests.post(
                f"{self.base_url}/pause",
                json={"thread_id": thread_id},
                timeout=15,
            )
            return r.json()
        except Exception as e:
            return {"success": False, "message": str(e)}

    def export_conversation(self, thread_id, model, file_format):
        try:
            r = requests.post(
                f"{self.base_url}/export-conversation",
                json={
                    "thread_id": thread_id,
                    "file_format": file_format,
                    "model": model,
                },
                timeout=60,
            )
            if not r.ok:
                return None
            ext = "md" if file_format == "md" else "tex"
            return r.content, f"conversation.{ext}"
        except Exception:
            return None

    def export_report(self, thread_id, model, file_format):
        try:
            r = requests.post(
                f"{self.base_url}/export-report",
                json={
                    "thread_id": thread_id,
                    "file_format": file_format,
                    "model": model,
                },
                timeout=60,
            )
            if not r.ok:
                return None
            ext = "md" if file_format == "md" else "tex"
            return r.content, f"research_report.{ext}"
        except Exception:
            return None