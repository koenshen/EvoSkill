"""Opt-in, per-run loopback relay for the fixed OpenCode Chat Completions provider."""
from __future__ import annotations

import json
import logging
import os
import secrets
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import httpx

_ROLE_HEADER = "X-EvoSkill-Trace-Role"
_REQUEST_KEYS = ("model", "messages", "tools", "tool_choice", "max_tokens", "max_completion_tokens",
                 "temperature", "top_p", "stop", "stream", "stream_options", "response_format",
                 "reasoning_effort", "thinking")
_HOP_HEADERS = {"connection", "transfer-encoding", "content-length", "content-encoding", "keep-alive",
                "te", "trailer", "upgrade", "proxy-authenticate", "proxy-authorization"}
_write_lock = threading.Lock()


def _warn(exc):
    # Logging failures cannot turn an already paid completion into a retry.
    try:
        logging.getLogger(__name__).warning("LLM trace write failed: %s", type(exc).__name__)
    except Exception:
        pass


def _append(path, record):
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    with _write_lock:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as output:
            output.write(line)


class _Completion:
    """Reassemble only the first choice. The usage-only SSE chunk often arrives last."""

    def __init__(self):
        self.parts = {}
        self.calls = {}
        self.details = []
        self.meta = {}
        self.finish = None
        self.seen = False

    def add(self, obj):
        if "error" in obj:
            raise ValueError("upstream error")
        for key in ("id", "model", "usage"):
            if obj.get(key) is not None:
                self.meta[key] = obj[key]
        for choice in obj.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            self.seen = True
            self.finish = choice.get("finish_reason") or self.finish
            msg = choice.get("delta") or choice.get("message") or {}
            for key in ("content", "reasoning_content", "reasoning", "thinking", "refusal"):
                if msg.get(key) is not None:
                    self.parts.setdefault(key, []).append(msg[key])
            self.details.extend(msg.get("reasoning_details") or [])
            for pos, part in enumerate(msg.get("tool_calls") or []):
                call = self.calls.setdefault(part.get("index", pos), {"function": {}})
                for key in ("id", "type"):
                    if part.get(key):
                        call[key] = part[key]
                for key, value in (part.get("function") or {}).items():
                    if value is not None:
                        call["function"][key] = call["function"].get(key, "") + value

    def write(self, directory, role, body):
        if not self.seen:
            raise ValueError("missing completion")
        request = json.loads(body)
        parts = {k: "".join(v) if all(isinstance(x, str) for x in v) else v[0] if len(v) == 1 else v
                 for k, v in self.parts.items()}
        answer = {
            "content": parts.get("content"),
            "reasoning_content": parts.get("reasoning_content", parts.get("reasoning")),
            "finish_reason": self.finish,
        }
        for key in ("thinking", "refusal"):
            if key in parts:
                answer[key] = parts[key]
        if self.details:
            answer["reasoning_details"] = self.details
        if self.calls:
            # StructuredOutput often carries the answer solely in function.arguments.
            answer["tool_calls"] = [self.calls[k] for k in sorted(self.calls)]
            for call in answer["tool_calls"]:
                fn = call["function"]
                if fn.get("name") == "StructuredOutput":
                    try:
                        parsed = json.loads(fn.get("arguments", ""))
                    except (TypeError, ValueError):
                        continue  # Still retain a truncated or malformed tool call verbatim.
                    if isinstance(parsed, dict) and "final_answer" in parsed:
                        answer["final_answer"] = parsed["final_answer"]
        _append(directory / f"{role}.jsonl", {
            "call_id": uuid4().hex, "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": "EvoSkill", "model": self.meta.get("model") or request.get("model"),
            "response_id": self.meta.get("id"), "role": role,
            "stage": "rollout" if role == "target" else "optimizer",
            "request": {key: request[key] for key in _REQUEST_KEYS if key in request},
            "response": answer, "usage": self.meta.get("usage"),
        })


def _record_stream(completion):
    """Consume network fragments without decoding incomplete UTF-8 characters."""
    pending = b""
    data = []
    while True:
        chunk = yield
        lines = (pending + chunk).split(b"\n")
        pending = lines.pop()
        for line in lines:
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                payload = b"\n".join(data)
                data.clear()
                if payload != b"[DONE]":
                    completion.add(json.loads(payload))


class _Relay(ThreadingHTTPServer):
    request_queue_size = 128


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass  # No paths, credentials, or response bodies in the console.

    def do_POST(self):
        role = self.server.roles.get(self.headers.get(_ROLE_HEADER))
        if self.path != "/v1/chat/completions" or not role:
            self.send_error(403)
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or "Transfer-Encoding" in self.headers:
            self.send_error(411)
            return
        body = self.rfile.read(int(length))
        # Do not copy the local Host or role header to the real provider.
        skip = _HOP_HEADERS | {"host", _ROLE_HEADER.lower(), "accept-encoding"}
        headers = {k: v for k, v in self.headers.items() if k.lower() not in skip}
        headers.update(self.server.upstream_headers)
        headers["Accept-Encoding"] = "identity"
        started = False
        try:
            with httpx.stream("POST", self.server.url, content=body, headers=headers,
                              timeout=1800, follow_redirects=False) as upstream:
                self.send_response_only(upstream.status_code)
                for k, v in upstream.headers.multi_items():
                    if k.lower() not in _HOP_HEADERS:
                        self.send_header(k, v)
                # End chunks only on clean EOF. A broken stream must remain a
                # transport error to OpenCode, never a successful partial answer.
                has_body = upstream.status_code not in {204, 304}
                if has_body:
                    self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                started = True
                if has_body:
                    self.forward(upstream, role, body)
                    self.wfile.write(b"0\r\n\r\n")
        except httpx.HTTPError:
            self.close_connection = True
            if not started:
                self.send_error(502, "Upstream connection failed")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def forward(self, upstream, role, body):
        completion = _Completion() if upstream.is_success else None
        streamed = "text/event-stream" in upstream.headers.get("content-type", "").lower()
        sink = _record_stream(completion) if streamed else None
        if sink:
            next(sink)
        raw = bytearray()
        for chunk in upstream.iter_bytes():
            if not chunk:
                continue
            self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
            if completion is not None:
                try:
                    if sink:
                        sink.send(chunk)
                    else:
                        raw.extend(chunk)
                except Exception as exc:
                    completion = None
                    _warn(exc)
        if completion is not None:
            try:
                if sink:
                    sink.send(b"\n\n")
                else:
                    completion.add(json.loads(raw))
                completion.write(self.server.directory, role, body)
            except Exception as exc:
                _warn(exc)


@contextmanager
def traced_gateway(server_env: dict, directory: Path):
    """Keep the model aliases and tools unchanged. Route only this OpenCode process."""
    config = json.loads(server_env["OPENCODE_CONFIG_CONTENT"])
    provider = config["provider"]["evoskill"]
    options = provider["options"]
    with _Relay(("127.0.0.1", 0), _Handler) as relay:
        relay.directory = directory
        relay.url = options["baseURL"].rstrip("/") + "/chat/completions"
        relay.upstream_headers = options.pop("headers", {})
        relay.roles = {}
        for role in ("target", "optimizer"):
            # Opaque per-run tags distinguish roles even with an identical model ID.
            tag = secrets.token_hex(24)
            relay.roles[tag] = role
            provider["models"][role].setdefault("headers", {})[_ROLE_HEADER] = tag
        options["baseURL"] = f"http://127.0.0.1:{relay.server_port}/v1"
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        try:
            yield {**server_env, "OPENCODE_CONFIG_CONTENT": json.dumps(config)}
        finally:
            relay.shutdown()
            thread.join()
