"""Tests for the opencode harness executor (httpx-based, no Python SDK)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import src.harness.opencode.executor as executor
from src.harness.agent import Agent
from src.harness.sdk_config import set_sdk
from src.schemas import AgentResponse


@pytest.fixture(autouse=True)
def _reset_sdk():
    set_sdk("claude")
    yield
    set_sdk("claude")


@pytest.fixture(autouse=True)
def _reset_executor_state(monkeypatch):
    monkeypatch.setattr(executor, "_SERVERS", {})
    monkeypatch.setattr(executor, "_SKILL_VERSIONS", {})
    monkeypatch.delenv("LLM_TRACE_DIR", raising=False)


def _child(pid, code=None):
    proc = MagicMock(pid=pid, returncode=code)
    proc.poll.side_effect = lambda: proc.returncode
    return proc


def _fake_httpx_response(json_data, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status = MagicMock()
    return resp


def _make_server_responses():
    """Return (session_create, chat, messages) httpx responses."""
    session = _fake_httpx_response({"id": "ses-1"})
    chat = _fake_httpx_response({
        "info": {
            "role": "assistant",
            "modelID": "minimax/minimax-m2.7",
            "providerID": "openrouter",
            "cost": 0.05,
            "tokens": {"input": 10, "output": 5},
            "structured": {"final_answer": "4", "reasoning": "basic arithmetic"},
        }
    })
    messages = _fake_httpx_response([
        {
            "info": {
                "role": "assistant",
                "cost": 0.05,
                "tokens": {"input": 10, "output": 5},
                "structured": {"final_answer": "4", "reasoning": "basic arithmetic"},
            },
            "parts": [{"type": "text", "text": "4"}],
        }
    ])
    return session, chat, messages


class TestExecuteQuery:
    def test_sends_nested_model_and_parses_structured_output(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ):
        set_sdk("opencode")
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
        popen_calls = []
        session_resp, chat_resp, msgs_resp = _make_server_responses()

        monkeypatch.setattr(executor, "_find_free_port", lambda: 5555)
        monkeypatch.setattr(executor, "_push_provider_auth", lambda *a: None)
        monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: (popen_calls.append(kw), _child(99))[1])
        monkeypatch.setattr("time.sleep", lambda _: None)
        monkeypatch.setattr(executor, "_wait_for_port", lambda *a, **kw: None)

        async def fake_post(url, **kwargs):
            if url == "/session":
                return session_resp
            if "/message" in url:
                body = kwargs.get("json", {})
                assert "model" in body
                assert body["model"]["providerID"] == "openrouter"
                assert body["model"]["modelID"] == "minimax/minimax-m2.7"
                return chat_resp
            raise ValueError(f"unexpected url: {url}")

        async def fake_get(url, **kwargs):
            return msgs_resp

        mock_client = AsyncMock()
        mock_client.post = fake_post
        mock_client.get = fake_get
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=mock_client):
            options = {
                "system": "Answer questions.",
                "format": {"type": "json_schema", "schema": AgentResponse.model_json_schema()},
                "tools": {"read": True, "bash": True},
                "mode": "build",
                "provider_id": "openrouter",
                "model_id": "minimax/minimax-m2.7",
                "model": "openrouter/minimax/minimax-m2.7",
                "cwd": str(tmp_path),
            }
            result = asyncio.run(executor.execute_query(options, "What is 2+2?"))

        assert popen_calls
        assert popen_calls[0]["cwd"] == str(tmp_path)
        assert popen_calls[0]["stderr"] is None

        fields = executor.parse_response(result, AgentResponse, lambda: options)
        assert fields["output"] is not None
        assert fields["output"].final_answer == "4"
        assert fields["total_cost_usd"] == 0.05
        assert fields["parse_error"] is None

    def test_reuses_server_on_concurrent_calls(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ):
        set_sdk("opencode")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
        popen_count = 0

        def fake_popen(*a, **kw):
            nonlocal popen_count
            popen_count += 1
            return _child(100 + popen_count)

        monkeypatch.setattr(executor, "_find_free_port", lambda: 6666)
        monkeypatch.setattr(executor, "_push_provider_auth", lambda *a: None)
        monkeypatch.setattr("subprocess.Popen", fake_popen)
        monkeypatch.setattr("time.sleep", lambda _: None)
        monkeypatch.setattr(executor, "_wait_for_port", lambda *a, **kw: None)

        options = {"cwd": str(tmp_path), "provider_id": "anthropic", "model_id": "claude-sonnet-4-6"}

        url1 = executor._ensure_server(options)
        assert popen_count == 1

        url2 = executor._ensure_server(options)
        assert popen_count == 1
        assert url1 == url2


@pytest.mark.parametrize("exit_code", [0, 1, -9])
def test_exited_server_replaced_once_and_skill_changes_still_restart(tmp_path, monkeypatch, exit_code):
    skill = tmp_path / ".claude" / "skills" / "demo" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("v1")
    options = {"cwd": str(tmp_path), "server_env": {"EXAMPLE": "same"}}
    old, replacement, updated = _child(11), _child(12), _child(13)
    spawn = MagicMock(side_effect=[old, replacement, updated])
    monkeypatch.setattr(executor.subprocess, "Popen", spawn)
    monkeypatch.setattr(executor, "_find_free_port", iter([8001, 8002, 8003]).__next__)
    monkeypatch.setattr(executor, "_wait_for_port", MagicMock())

    assert executor._ensure_server(options).endswith(":8001")
    old.returncode = exit_code
    with ThreadPoolExecutor(max_workers=4) as pool:
        urls = list(pool.map(executor._ensure_server, [options] * 8))
    assert set(urls) == {"http://127.0.0.1:8002"}
    assert spawn.call_count == 2
    assert spawn.call_args.kwargs["env"]["EXAMPLE"] == "same"
    old.terminate.assert_not_called()
    replacement.terminate.assert_not_called()

    skill.write_text("v2")
    assert executor._ensure_server(options).endswith(":8003")
    replacement.terminate.assert_called_once()


@pytest.mark.parametrize("died", [True, False])
def test_agent_retry_only_restarts_exited_process(tmp_path, monkeypatch, died):
    set_sdk("opencode")
    options = {"cwd": str(tmp_path), "server_env": {}}
    first, second = _child(21), _child(22)
    spawn = MagicMock(side_effect=[first, second])
    monkeypatch.setattr(executor.subprocess, "Popen", spawn)
    monkeypatch.setattr(executor, "_find_free_port", iter([8101, 8102]).__next__)
    monkeypatch.setattr(executor, "_wait_for_port", MagicMock())
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    session, chat, _ = _make_server_responses()
    client = AsyncMock()
    client.__aenter__.return_value = client
    requests = []

    async def post(url, **kwargs):
        requests.append(url)
        if len(requests) == 2:
            if died:
                first.returncode = 1
            raise httpx.RemoteProtocolError("Server disconnected")
        return session if url == "/session" else chat

    client.post = post
    with patch("httpx.AsyncClient", return_value=client) as connect:
        trace = asyncio.run(Agent(options, AgentResponse).run("2 + 2?"))
    assert trace.output.final_answer == "4"
    assert requests == ["/session", "/session/ses-1/message"] * 2
    sleep.assert_awaited_once_with(30)
    assert spawn.call_count == (2 if died else 1)
    assert connect.call_args.kwargs["base_url"].endswith(":8102" if died else ":8101")
    first.terminate.assert_not_called()


def test_startup_exit_and_stderr_append(tmp_path, monkeypatch):
    trace_dir = tmp_path / "traces"
    monkeypatch.setenv("LLM_TRACE_DIR", str(trace_dir))
    options = {"cwd": str(tmp_path), "server_env": {}}
    streams = []
    children = iter([_child(41, 17), _child(42)])

    def spawn(*args, stderr, **kwargs):
        child = next(children)
        streams.append(stderr)
        stderr.write(f"pid={child.pid}\n".encode())
        return child

    monkeypatch.setattr(executor.subprocess, "Popen", spawn)
    monkeypatch.setattr(executor, "_find_free_port", lambda: 8201)
    monkeypatch.setattr(executor.socket, "create_connection", MagicMock())
    with pytest.raises(ChildProcessError, match="17"):
        executor._ensure_server(options)
    assert not executor._SERVERS
    assert executor._ensure_server(options).endswith(":8201")
    assert (trace_dir / "opencode.stderr.log").read_text().splitlines() == ["pid=41", "pid=42"]
    assert all(stream.closed for stream in streams)


def test_stderr_falls_back_to_parent_if_directory_unavailable(tmp_path, monkeypatch):
    blocked = tmp_path / "not-a-directory"
    blocked.touch()
    monkeypatch.setenv("LLM_TRACE_DIR", str(blocked))
    spawn = MagicMock(return_value=_child(51))
    monkeypatch.setattr(executor.subprocess, "Popen", spawn)
    monkeypatch.setattr(executor, "_wait_for_port", MagicMock())
    executor._ensure_server({"cwd": str(tmp_path), "server_env": {}})
    assert spawn.call_args.kwargs["stderr"] is None


def test_interrupted_start_does_not_leave_a_child_or_cached_port(tmp_path, monkeypatch):
    child = _child(52)
    monkeypatch.setattr(executor.subprocess, "Popen", MagicMock(return_value=child))
    monkeypatch.setattr(executor, "_wait_for_port", MagicMock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        executor._ensure_server({"cwd": str(tmp_path), "server_env": {}})
    child.terminate.assert_called_once()
    assert not executor._SERVERS


class TestShutdown:
    def test_shutdown_project_server_only_stops_its_own_child(self, tmp_path):
        key = str(tmp_path.resolve())
        other = str((tmp_path / "other").resolve())
        first, second = _child(1234), _child(5678)
        executor._SERVERS.update({key: (first, 7777), other: (second, 8888)})
        executor._SKILL_VERSIONS[key] = b"version"

        executor.shutdown_project_server(tmp_path)

        first.terminate.assert_called_once()
        first.wait.assert_called_once_with(timeout=1)
        second.terminate.assert_not_called()
        assert key not in executor._SKILL_VERSIONS
        assert list(executor._SERVERS) == [other]

    def test_shutdown_all_servers_skips_dead_child_and_reaps_stubborn_child(self, tmp_path):
        dead, stubborn = _child(111, 1), _child(222)
        stubborn.wait.side_effect = [executor.subprocess.TimeoutExpired("opencode", 1), 0]
        executor._SERVERS[str(tmp_path / "a")] = (dead, 8001)
        executor._SERVERS[str(tmp_path / "b")] = (stubborn, 8002)

        executor.shutdown_all_servers()

        dead.terminate.assert_not_called()
        stubborn.terminate.assert_called_once()
        stubborn.kill.assert_called_once()
        assert stubborn.wait.call_count == 2
        assert not executor._SERVERS


class TestParseResponse:
    def test_parse_error_when_no_assistant_message(self):
        payload = {"session_id": "s1", "chat_info": {}, "messages": []}
        fields = executor.parse_response(
            [payload], AgentResponse, lambda: {"model": "test", "tools": {}}
        )
        assert fields["output"] is None
        assert fields["parse_error"] is not None

    def test_text_fallback_when_structured_is_invalid(self):
        payload = {
            "session_id": "s1",
            "chat_info": {},
            "messages": [{
                "info": {
                    "role": "assistant",
                    "structured": {"wrong": "fields"},
                    "cost": 0, "tokens": {},
                },
                "parts": [{"type": "text", "text": '{"final_answer": "7", "reasoning": "fallback"}'}],
            }],
        }
        fields = executor.parse_response(
            [payload], AgentResponse, lambda: {"model": "test", "tools": {}}
        )
        assert fields["output"] is not None
        assert fields["output"].final_answer == "7"
        assert fields["parse_error"] is None
