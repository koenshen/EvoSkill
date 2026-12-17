"""Exercise the real local relay against a mock transport, never a model endpoint."""
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest

from examples.searchqa import run, trace_gateway as gateway

USAGE = {"prompt_tokens": 17, "completion_tokens": 8, "total_tokens": 25,
         "completion_tokens_details": {"reasoning_tokens": 5}}
KEY = "offline-dummy-credential"


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False).encode()


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://offline.invalid/api/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", KEY)
    for role in ("TARGET", "OPTIMIZER"):
        monkeypatch.setenv(f"{role}_OPENAI_COMPATIBLE_MAX_TOKENS", "131072")
    return run.gateway_environment(tmp_path, "same-deployment")


def provider(env):
    return json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["evoskill"]


def post(client, config, role, data):
    headers = {"Authorization": "Bearer " + KEY, **config["models"][role]["headers"]}
    return client.post(config["options"]["baseURL"] + "/chat/completions", content=data, headers=headers)


def records(directory, role):
    path = directory / (role + ".jsonl")
    assert path.stat().st_mode & 0o077 == 0
    text = path.read_text()
    assert KEY not in text
    return [json.loads(line) for line in text.splitlines()]


def test_forward_json_both_roles_and_preserve_request(env, tmp_path, monkeypatch):
    seen = []
    def backend(req):
        assert str(req.url) == "https://offline.invalid/api/v1/chat/completions"
        assert req.headers["authorization"] == "Bearer " + KEY
        assert gateway._ROLE_HEADER not in req.headers
        assert req.headers["host"] == "offline.invalid"
        seen.append(req.content)
        msg = {"content": "ok", "reasoning_content": "模拟正文"}
        return httpx.Response(200, json={"id": "req", "model": "served", "usage": USAGE,
                                         "choices": [{"message": msg, "finish_reason": "stop"}]})

    old = provider(env)
    state = random.getstate()
    with httpx.Client(transport=httpx.MockTransport(backend)) as stub, httpx.Client(trust_env=False) as local:
        monkeypatch.setattr(gateway.httpx, "stream", stub.stream)
        with gateway.traced_gateway(env, tmp_path) as traced:
            cfg = provider(traced)
            for role, setting in old["models"].items():
                assert {k: v for k, v in cfg["models"][role].items() if k != "headers"} == setting
            assert local.post(cfg["options"]["baseURL"] + "/chat/completions").status_code == 403
            def request(i):
                body = encoded({"model": "same-deployment", "max_tokens": 131072,
                                "messages": [{"role": "user", "content": f"{i}\n问题"}]})
                r = post(local, cfg, "target" if i % 2 else "optimizer", body)
                assert r.json()["usage"] == USAGE
                return body
            with ThreadPoolExecutor(max_workers=8) as pool:
                sent = list(pool.map(request, range(24)))
    assert sorted(sent) == sorted(seen)
    assert old == provider(env) and state == random.getstate()
    ids = set()
    for parity, role in enumerate(("optimizer", "target")):
        rows = records(tmp_path, role)
        assert sorted(encoded(row["request"]["messages"]) for row in rows) == sorted(
            encoded(json.loads(body)["messages"]) for body in sent[parity::2])
        for row in rows:
            assert row["role"] == role and row["method"] == "EvoSkill"
            assert row["usage"] == USAGE and row["request"]["max_tokens"] == 131072
            assert row["model"] == "served" and row["response_id"] == "req"
            assert row["response"] == {"content": "ok", "reasoning_content": "模拟正文", "finish_reason": "stop"}
            ids.add(row["call_id"])
    assert len(ids) == len(sent)


def test_sse_passes_through_immediately_and_joins_tool_arguments(env, tmp_path, monkeypatch):
    def chunk(delta, finish=None):
        return b"data: " + encoded({"choices": [{"delta": delta, "finish_reason": finish}]}) + b"\r\n\r\n"

    first = chunk({"reasoning_content": "模拟"})
    tool = {"index": 0, "id": "tc", "type": "function",
            "function": {"name": "StructuredOutput", "arguments": '{"final_answer":'}}
    last = (chunk({"reasoning_content": "片段", "content": "ok"}) + chunk({"tool_calls": [tool]})
            + chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"42"}'}}]}, "tool_calls")
            + b"data: " + encoded({"usage": USAGE, "choices": []}) + b"\n\ndata: [DONE]\n\n")
    received = threading.Event()

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield first
            assert received.wait(5)
            for b in last:
                yield bytes([b])

    def backend(req):
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Stream())

    with httpx.Client(transport=httpx.MockTransport(backend)) as stub, httpx.Client(trust_env=False) as client:
        monkeypatch.setattr(gateway.httpx, "stream", stub.stream)
        with gateway.traced_gateway(env, tmp_path) as traced:
            cfg = provider(traced)
            url = cfg["options"]["baseURL"] + "/chat/completions"
            with client.stream("POST", url, headers=cfg["models"]["target"]["headers"],
                               json={"model": "same-deployment", "stream": True}) as res:
                buf = bytearray()
                for part in res.iter_bytes():
                    buf.extend(part)
                    if len(buf) >= len(first):
                        received.set()
                assert buf == first + last
    row, = records(tmp_path, "target")
    assert row["usage"] == USAGE
    assert row["response"]["reasoning_content"] == "模拟片段"
    assert row["response"]["content"] == "ok"
    assert row["response"]["final_answer"] == "42"
    assert row["response"]["tool_calls"][0]["function"]["arguments"] == '{"final_answer":"42"}'


def test_interrupted_stream_is_not_a_success(env, tmp_path, monkeypatch):
    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            raise httpx.ReadError("upstream disconnected")

    def backend(req):
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Interrupted())

    with httpx.Client(transport=httpx.MockTransport(backend)) as stub, httpx.Client(trust_env=False) as client:
        monkeypatch.setattr(gateway.httpx, "stream", stub.stream)
        with gateway.traced_gateway(env, tmp_path) as traced, pytest.raises(httpx.RemoteProtocolError):
            post(client, provider(traced), "target", b'{"model":"same-deployment","stream":true}')
    assert not (tmp_path / "target.jsonl").exists()


def test_passthrough_failures_and_no_extra_requests(env, tmp_path, monkeypatch):
    ok = encoded({"choices": [{"message": {"content": "ok"}}]})
    responses = [httpx.Response(429, content=b"slow", headers={"Retry-After": "8"}),
                 httpx.Response(200, content=ok), httpx.Response(200, content=ok)]
    with httpx.Client(transport=httpx.MockTransport(lambda req: responses.pop(0))) as stub:
        monkeypatch.setattr(gateway.httpx, "stream", stub.stream)
        with gateway.traced_gateway(env, tmp_path) as traced, httpx.Client(trust_env=False) as client:
            def request():
                return post(client, provider(traced), "optimizer", b'{"model":"same-deployment"}')
            first = request()
            assert (first.status_code, first.headers["retry-after"], first.content) == (429, "8", b"slow")
            assert not (tmp_path / "optimizer.jsonl").exists()
            assert request().content == ok
            row, = records(tmp_path, "optimizer")
            assert row["usage"] is None and row["response"]["reasoning_content"] is None
            monkeypatch.setattr(gateway, "_append", lambda *args: (_ for _ in ()).throw(OSError("full")))
            assert request().content == ok
            assert len(records(tmp_path, "optimizer")) == 1
    assert not responses


@pytest.mark.parametrize("enabled", [False, True])
def test_opt_in_integration(env, tmp_path, monkeypatch, enabled):
    import asyncio
    from src import harness
    from unittest.mock import AsyncMock

    monkeypatch.setenv("LLM_TRACE_DIR", str(tmp_path / "traces") if enabled else "")
    monkeypatch.setattr(harness, "set_sdk", lambda _: None)
    runner = AsyncMock()
    monkeypatch.setattr(run, "_run_benchmark", runner)
    args = SimpleNamespace(harness="openai-compatible", work_dir=tmp_path, model="same-deployment")
    asyncio.run(run.run(args, {}))
    config = provider(runner.await_args.args[-1])
    if enabled:
        assert config["options"]["baseURL"].startswith("http://127.0.0.1:")
    else:
        assert config == provider(env)
    assert not (tmp_path / "traces").exists()
