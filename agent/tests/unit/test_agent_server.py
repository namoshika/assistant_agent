import importlib
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pytest_mock import MockerFixture

from assistant_agent.utils.workflow import Agent


def test_lifespan_01(mocker: MockerFixture):
    """起動した全エージェントが、agent_id ごとの model_id で公開されること.

    観点1: GET /api/models に assistant_{agent_id} が2つ含まれること
    観点2: POST /api/chat/completions が model ごとに対応するエージェントを呼ぶこと
    """
    # 試験準備
    from assistant_agent import agent_server

    rune = _fake_agent("rune")
    holo = _fake_agent("holo")
    init_harness = mocker.patch("assistant_agent.agent_server.agent_bot.init_harness")
    init_harness.return_value.__aenter__.return_value = [rune, holo]
    init_harness.return_value.__aexit__.return_value = False

    # 試験実施
    with TestClient(agent_server.app) as client:
        models = client.get("/api/models")
        replies = {
            model: client.post(
                "/api/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": "こんにちは"}]},
            )
            for model in ("assistant_rune", "assistant_holo")
        }

    # 結果検証
    # 観点1: GET /api/models に assistant_{agent_id} が2つ含まれること
    assert {model["id"] for model in models.json()["data"]} == {"assistant_rune", "assistant_holo"}
    # 観点2: POST /api/chat/completions が model ごとに対応するエージェントを呼ぶこと
    for model, agent in (("assistant_rune", rune), ("assistant_holo", holo)):
        assert replies[model].json()["choices"][0]["message"]["content"] == agent.reply_text
        agent.ainvoke.assert_awaited_once()


def test_mode_01(monkeypatch: pytest.MonkeyPatch):
    """AA_MODE が、起動構成 MODE になること.

    観点1: AA_MODE=MULTI の場合、MODE が MULTI になること
    観点2: 未設定または空文字の場合、MODE が SAMPLE になること
    観点3: 不正値（小文字の multi を含む）の場合、読み込み時に ValueError となること
    """
    # 試験準備
    from assistant_agent import agent_server

    # 試験実施、結果検証
    # 観点1: AA_MODE=MULTI の場合、MODE が MULTI になること
    monkeypatch.setenv("AA_MODE", "MULTI")
    assert importlib.reload(agent_server).MODE == "MULTI"
    # 観点2: 未設定または空文字の場合、MODE が SAMPLE になること
    monkeypatch.delenv("AA_MODE")
    assert importlib.reload(agent_server).MODE == "SAMPLE"
    monkeypatch.setenv("AA_MODE", "")
    assert importlib.reload(agent_server).MODE == "SAMPLE"
    # 観点3: 不正値（小文字の multi を含む）の場合、読み込み時に ValueError となること
    for value in ("OTHER", "multi"):
        monkeypatch.setenv("AA_MODE", value)
        with pytest.raises(ValueError):
            importlib.reload(agent_server)


def _fake_agent(agent_id: str) -> MagicMock:
    """agent_id と、固定の応答を返す ainvoke() を持つ Agent のモックを作る."""
    agent = MagicMock(spec=Agent)
    agent.agent_id = agent_id
    agent.reply_text = f"{agent_id} の応答"
    agent.ainvoke.return_value = [AIMessage(content=agent.reply_text, id=f"{agent_id}-1")]
    return agent
