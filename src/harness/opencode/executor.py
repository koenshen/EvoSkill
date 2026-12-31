"""OpenCode harness — server management, query execution, response parsing.

Uses raw httpx to talk to the opencode server (the Python SDK sends
model/provider as flat fields which the server ignores; the correct
format is a nested ``model: {providerID, modelID}`` object).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import socket
import subprocess
import threading
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO, Callable, Type

import httpx
from pydantic import BaseModel, ValidationError

from ..provider_auth import (
    PROVIDER_ENV_KEYS,
    apply_provider_auth_env,
    ensure_provider_api_key,
)

# ── module-level state ────────────────────────────────────────────────
_SERVERS: dict[str, tuple[subprocess.Popen, int]] = {}
_SERVER_LOCK = threading.RLock()
_SKILL_VERSIONS: dict[str, bytes] = {}
_logger = logging.getLogger(__name__)

_TIMEOUT = 1800  # per-request HTTP timeout (30 min — opencode agents can take 15+ min on complex queries)


# ── provider auth ─────────────────────────────────────────────────────

def _push_provider_auth(base_url: str) -> None:
    """Push all available API keys from env into the opencode server's auth store.

    The opencode server reads credentials from its own auth store, not env vars.
    This syncs any provider keys found in the environment so the server can
    authenticate regardless of which provider the user configures.
    """
    for provider, env_vars in PROVIDER_ENV_KEYS.items():
        for var in env_vars:
            key = os.environ.get(var)
            if key:
                try:
                    httpx.put(
                        f"{base_url}/auth/{provider}",
                        json={"type": "api", "key": key},
                        timeout=5,
                    )
                except Exception:
                    pass
                break


# ── server lifecycle ──────────────────────────────────────────────────

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _resolve_key(cwd: str | Path | None) -> str:
    return str(Path(cwd).resolve()) if cwd else ""


def _stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    except (ProcessLookupError, PermissionError):
        pass


def shutdown_project_server(project_root: str | Path | None) -> None:
    key = _resolve_key(project_root)
    with _SERVER_LOCK:
        server = _SERVERS.pop(key, None)
        _SKILL_VERSIONS.pop(key, None)
        if server is not None:
            _stop_process(server[0])


def shutdown_all_servers() -> None:
    with _SERVER_LOCK:
        for key in list(_SERVERS):
            shutdown_project_server(key)


def _server_stderr(env: dict[str, str]) -> AbstractContextManager[BinaryIO | None]:
    """Append across restarts, or inherit stderr (run.log for the tmux launcher)."""
    directory = env.get("LLM_TRACE_DIR")
    if directory:
        path = Path(directory) / "opencode.stderr.log"
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            return os.fdopen(os.open(path, flags, 0o600), "ab")
        except OSError as exc:
            _logger.warning("Cannot open OpenCode stderr log, inheriting stderr: %s", exc)
    return nullcontext(None)


def _wait_for_port(port: int, proc: subprocess.Popen, timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise ChildProcessError(f"OpenCode exited during startup (code {proc.returncode})")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.5)


def _ensure_server(options: dict[str, Any]) -> str:
    """Return ``http://127.0.0.1:<port>`` for a running opencode server.

    Servers are owned by this process and isolated by project.
    """
    # Serialize only lifecycle operations. HTTP queries still run concurrently.
    with _SERVER_LOCK:
        return _ensure_server_locked(options)


def _ensure_server_locked(options: dict[str, Any]) -> str:
    key = _resolve_key(options.get("cwd"))
    server_env = options.get("server_env")
    if server_env is not None:
        # OpenCode caches its skill catalog. An optimizer edit or checkout changes
        # the skill seen by subsequent answer sessions, including held-out test.
        digest = hashlib.sha256()
        for path in sorted((Path(key) / ".claude" / "skills").glob("*/SKILL.md")):
            digest.update(path.parent.name.encode() + b"\0" + path.read_bytes() + b"\0")
        version = digest.digest()
        if key in _SKILL_VERSIONS and _SKILL_VERSIONS[key] != version:
            shutdown_project_server(key)
        _SKILL_VERSIONS[key] = version

    if key in _SERVERS:
        proc, port = _SERVERS[key]
        code = proc.poll()
        if code is None:
            return f"http://127.0.0.1:{port}"
        # Only discard a confirmed exit. A failed request may share a live server.
        del _SERVERS[key]
        _logger.warning("OpenCode PID %s exited (code %s), restarting for %s", proc.pid, code, key)

    port = _find_free_port()
    env = dict(os.environ)
    if server_env is None:
        apply_provider_auth_env(options.get("provider_id"), env)
    else:
        env.update(server_env)

    with _server_stderr(env) as stderr:
        proc = subprocess.Popen(
            ["opencode", "serve", "--port", str(port), "--hostname", "127.0.0.1"],
            cwd=options.get("cwd"),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            start_new_session=True,
        )

    try:
        _wait_for_port(port, proc)
    except BaseException:
        # A startup interruption must not orphan the detached child.
        _stop_process(proc)
        raise
    _SERVERS[key] = (proc, port)
    base_url = f"http://127.0.0.1:{port}"
    if server_env is None:
        _push_provider_auth(base_url)
    return base_url


# ── query execution ──────────────────────────────────────────────────

def _as_message(chat_info: Any) -> dict[str, Any]:
    """Coerce an opencode ``POST /session/{id}/message`` response into the
    ``{"info": {...}, "parts": [...]}`` shape that :func:`parse_response` expects.

    The server returns the full assistant message as ``{"info": ..., "parts": ...}``;
    a bare info dict (optionally carrying a ``parts`` key) is also tolerated so the
    parser keeps working if the response envelope changes across opencode versions.
    """
    if not isinstance(chat_info, dict):
        return {"info": {}, "parts": []}
    if isinstance(chat_info.get("info"), dict):
        return {"info": chat_info["info"], "parts": chat_info.get("parts") or []}
    parts = chat_info.get("parts") or []
    info = {k: v for k, v in chat_info.items() if k != "parts"}
    return {"info": info, "parts": parts}


async def execute_query(options: dict[str, Any], query: str) -> list[Any]:
    if not isinstance(options, dict):
        raise TypeError(f"OpenCode executor requires dict options, got {type(options)}")

    if "server_env" not in options:
        ensure_provider_api_key(options.get("provider_id"))
    base_url = _ensure_server(options)

    async with httpx.AsyncClient(base_url=base_url, timeout=_TIMEOUT) as client:
        # 1. create session
        r = await client.post("/session", json={})
        r.raise_for_status()
        session_id = r.json()["id"]

        # 2. send message (nested model object — required by the server)
        body: dict[str, Any] = {
            "parts": [{"type": "text", "text": query}],
            "model": {
                "providerID": options.get("provider_id", "anthropic"),
                "modelID": options.get("model_id", "claude-sonnet-4-6"),
            },
        }
        if options.get("system"):
            body["system"] = options["system"]
        if options.get("tools"):
            body["tools"] = options["tools"]
            if "server_env" in options:
                # Unspecified OpenCode tools are otherwise enabled by default.
                body["tools"] = {"*": False, **options["tools"], "StructuredOutput": True}
        if options.get("mode"):
            body["mode"] = options["mode"]
        if options.get("format"):
            body["format"] = options["format"]

        # Only an explicitly extended proposal needs a longer local HTTP read.
        message_options = {}
        if options.get("message_timeout", 0) > _TIMEOUT:
            message_options["timeout"] = httpx.Timeout(_TIMEOUT, read=options["message_timeout"])
        r = await client.post(f"/session/{session_id}/message", json=body, **message_options)
        r.raise_for_status()
        chat_info = r.json()

        # 3. derive the assistant message from the POST response above.
        # We deliberately do NOT re-fetch via GET /session/{id}/message: on
        # opencode 1.16.x–1.17.4 that GET returns 400 whenever the session used a
        # json_schema format, because the server writes its own retryCount
        # bookkeeping into the message ``format`` field and then rejects it on
        # serialization (opencode #25430). The paid model call has already
        # succeeded here, so the re-fetch only raises a spurious HTTPStatusError
        # and forces a full (billable) retry. Each query runs in a fresh
        # single-turn session, so chat_info is the complete reply.
        messages = [_as_message(chat_info)]

    return [{"session_id": session_id, "chat_info": chat_info, "messages": messages}]


# ── response parsing ─────────────────────────────────────────────────

def parse_response(
    messages: list[Any],
    response_model: Type[BaseModel],
    get_options: Callable[[], Any],
) -> dict[str, Any]:
    payload = messages[0]
    all_msgs: list[dict] = payload.get("messages", [])

    # find last assistant message
    assistant_info: dict = {}
    assistant_parts: list[dict] = []
    for msg in reversed(all_msgs):
        info = msg.get("info", {})
        if info.get("role") == "assistant":
            assistant_info = info
            assistant_parts = msg.get("parts", [])
            break

    # extract text
    result_text = "".join(
        p.get("text", "") for p in assistant_parts if p.get("type") == "text"
    )

    # structured output
    output = None
    parse_error = None
    raw_structured = assistant_info.get("structured")

    if raw_structured is not None:
        try:
            output = response_model.model_validate(raw_structured)
        except (ValidationError, TypeError, ValueError) as e:
            parse_error = f"{type(e).__name__}: {e}"

    # fallback: parse JSON from text (even if structured failed)
    if output is None and result_text.strip():
        text = result_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            lines = lines[1:] if lines[0].startswith("```") else lines
            lines = lines[:-1] if lines and lines[-1].strip() == "```" else lines
            text = "\n".join(lines).strip()
        try:
            parsed = json.loads(text)
            output = response_model.model_validate(parsed)
            raw_structured = parsed
            parse_error = None
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as e:
            if parse_error is None:
                parse_error = f"{type(e).__name__}: {e}"

    if output is None and parse_error is None:
        parse_error = "No structured output returned (context limit likely exceeded)"

    # cost / usage
    cost = assistant_info.get("cost", 0.0) or 0.0
    usage = assistant_info.get("tokens", {}) or {}

    # model / tools from options
    opts = get_options()
    model = opts.get("model", "unknown") if isinstance(opts, dict) else "unknown"
    tools = list(opts.get("tools", {}).keys()) if isinstance(opts, dict) and opts.get("tools") else []

    session_id = payload.get("session_id", "unknown")

    return dict(
        uuid=session_id,
        session_id=session_id,
        model=model,
        tools=tools,
        duration_ms=0,
        total_cost_usd=cost,
        num_turns=1,
        usage=usage,
        result=result_text,
        is_error=parse_error is not None,
        output=output,
        parse_error=parse_error,
        raw_structured_output=raw_structured,
        messages=messages,
    )


atexit.register(shutdown_all_servers)
