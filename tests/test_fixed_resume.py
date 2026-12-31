"""Offline fixed-benchmark checkpoint and per-role timeout tests."""
import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from examples.searchqa import run
from src.cli.config import HarnessConfig
from src.harness import sdk_config
from src.harness.opencode import executor
from src.loop.runner import SelfImprovingLoop
from src.registry import ProgramConfig, ProgramManager


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    # These local-only fixture repos must not inherit partial Git config
    # pairs left after other tests restore empty environment values on Windows.
    monkeypatch.setenv("GIT_CONFIG_COUNT", "0")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Offline test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@localhost")
    monkeypatch.delenv("LLM_TRACE_DIR", raising=False)
    root = tmp_path / "old" / "workspace"
    run.initialize_workspace(root, "triviaqa")
    manager = ProgramManager(root)
    manager.create_program("base", ProgramConfig(name="base", system_prompt={}))
    for step, score in [(1, .83), (2, .855), (4, .835)]:
        name = f"iter-skill-{step}"
        manager.create_program(name, manager.get_current().mutate(name), parent="base")
        manager.update_frontier(name, score, 3)
    manager.switch_to("iter-skill-2")
    state = root / ".evoskill"
    (state / "feedback_history.md").write_text("preserved feedback")
    (state / "opencode").mkdir()
    (state / "loop_checkpoint.json").write_text(json.dumps({
        "iteration": 4, "category_offset": 4, "per_cat_offset": {"default": 8},
    }))
    cache = root / ".cache" / "runs"
    cache.mkdir(parents=True)
    (cache / "saved.json").write_text("{}")
    return root


def test_resume_at_five_preserves_frontier_sampling_and_total_budget(checkpoint, tmp_path, monkeypatch):
    dest = tmp_path / "new" / "workspace"
    state = dest / ".evoskill"
    old = checkpoint / ".evoskill" / "loop_checkpoint.json"
    original = old.read_bytes()
    seen = []
    calls = []

    async def answer(question):
        n = int(question.splitlines()[-1])
        seen.append(n)
        return SimpleNamespace(output=SimpleNamespace(final_answer="wrong" if n == 11 else "yes"),
                               total_cost_usd=0, summarize=lambda **kwargs: "trace")

    async def propose(query):
        assert "preserved feedback" in query
        saved = json.loads((state / "loop_checkpoint.json").read_text())
        assert saved["iteration"] == 5 and saved["per_cat_offset"] == {"default": 10}
        assert ProgramManager(dest).get_current_name() == "iter-skill-2"
        proposal = SimpleNamespace(proposed_skill="example", justification="because",
                                   action="edit", target_skill="brainstorming")
        return SimpleNamespace(output=proposal, total_cost_usd=0)

    def agents(workspace, *args):
        assert workspace == dest and args[-1] == 3600
        return SimpleNamespace(base=SimpleNamespace(run=answer),
                               skill_proposer=SimpleNamespace(run=propose),
                               skill_generator=SimpleNamespace(run=AsyncMock(
                                   return_value=SimpleNamespace(total_cost_usd=0, output=None))))

    async def dev(self, data):
        calls.append(self.manager.get_current_name())
        return .9

    splits = {k: [{"id": str(i), "question": str(i), "context": "x", "answers": ["yes"]}
                  for i in range(1, 17)] for k in ("train", "val", "test")}
    test = AsyncMock(return_value={"em": .88})
    monkeypatch.setattr(run, "evaluate_test", test)
    monkeypatch.setattr(run, "load_splits", lambda *args: splits)
    monkeypatch.setattr(run, "make_agents", agents)
    monkeypatch.setattr(SelfImprovingLoop, "_evaluate", dev)
    monkeypatch.setattr(sdk_config, "_current_sdk", "claude")
    monkeypatch.setattr(sys, "argv", ["run.py", "--benchmark", "triviaqa", "--resume-from",
                                      str(checkpoint), "--work-dir", str(dest), "--workers", "4",
                                      "--skill-proposer-timeout", "3600"])
    run.main()
    assert seen == [9, 10, 11, 12, 13, 14]
    assert calls == ["iter-skill-6"]
    assert json.loads((state / "loop_checkpoint.json").read_text())["iteration"] == 7
    result = json.loads((state / "train_result.json").read_text())
    assert result["iterations_completed"] == 7 and result["best_program"] == "iter-skill-6"
    assert test.await_count == 1 and test.await_args.args[2] == 4
    assert (dest / ".cache/runs/saved.json").read_text() == "{}"
    assert not (state / "opencode").exists()
    assert old.read_bytes() == original
    assert ProgramManager(checkpoint).get_best_from_frontier() == "iter-skill-2"
    assert "iter-skill-6" not in ProgramManager(checkpoint).list_programs()


def test_invalid_resume_does_not_overwrite_or_restart(checkpoint, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="benchmark mismatch"):
        run.check_resume(checkpoint, "bird")
    with pytest.raises(ValueError, match="outside"):
        run.restore_workspace(checkpoint, checkpoint / "new")
    with pytest.raises(FileExistsError):
        run.restore_workspace(checkpoint, tmp_path / "old")
    monkeypatch.setenv("LLM_TRACE_DIR", str(checkpoint.parent / "traces"))
    with pytest.raises(ValueError, match="LLM_TRACE_DIR"):
        run.restore_workspace(checkpoint, tmp_path / "new")
    cp = checkpoint / ".evoskill/loop_checkpoint.json"
    cp.write_text('{"iteration":4,"category_offset":4,"per_cat_offset":{"default":10}}')
    with pytest.raises(ValueError, match="sampling offsets"):
        run.check_resume(checkpoint, "triviaqa")
    cp.unlink()
    with pytest.raises(ValueError, match="loop_checkpoint"):
        run.check_resume(checkpoint, "triviaqa")


@pytest.mark.parametrize("timeout", [None, 3600])
def test_only_skill_proposer_timeout_changes(monkeypatch, tmp_path, timeout):
    monkeypatch.setattr(sdk_config, "_current_sdk", "opencode")
    harness = HarnessConfig(name="opencode", model="test/model")
    agents = run.make_agents(tmp_path, harness, {}, skill_proposer_timeout=timeout)
    client = AsyncMock()
    client.__aenter__.return_value = client
    reply = MagicMock()
    reply.json.return_value = {"id": "local"}
    client.post.return_value = reply
    monkeypatch.setattr(executor, "_ensure_server", lambda options: "http://127.0.0.1:0")
    monkeypatch.setattr(executor.httpx, "AsyncClient", MagicMock(return_value=client))
    for agent in (agents.base, agents.skill_proposer, agents.skill_generator,
                  agents.prompt_proposer, agents.prompt_generator):
        extended = agent is agents.skill_proposer and timeout is not None
        assert agent.timeout_seconds == (3600 if extended else 1200)
        assert agent.max_retries == 3
        asyncio.run(executor.execute_query(agent._get_options(), "offline"))
        post = client.post.await_args
        assert post.args == ("/session/local/message",)
        if extended:
            assert post.kwargs["timeout"].read == 3660
        else:
            assert "timeout" not in post.kwargs
        assert "message_timeout" not in post.kwargs["json"]


def test_invalid_proposal_timeout(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--check-data", "--skill-proposer-timeout", "0"])
    with pytest.raises(SystemExit, match="2"):
        run.main()
