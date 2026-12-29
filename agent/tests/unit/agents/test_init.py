import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import pytest
from langchain_core.messages import BaseMessage, HumanMessage
from pytest_mock import MockerFixture

from assistant_agent import agents
from assistant_agent.utils.absclass import HistoryStore
from assistant_agent.utils.context import CommonContext
from assistant_agent.utils.workflow import StatefulAgent
from tests.helpers import fake_chat_model

_REPLY_TIMEOUT_SECONDS = 5


@pytest.fixture()
def isolated_profile_dir(mocker: MockerFixture, tmp_path: Path) -> Path:
    """AA_PROFILE_DIR をテストごとの一時ディレクトリに差し替え、そのパスを返す."""
    mocker.patch.dict(os.environ, {"AA_PROFILE_DIR": str(tmp_path)})
    return tmp_path


@pytest.mark.parametrize("module_name", ["sample", "holo", "rune"])
async def test_get_agent_01(
    mocker: MockerFixture,
    module_name: str,
    history_store: HistoryStore,
    receive_reply: Callable[[StatefulAgent, BaseMessage, float], Awaitable[BaseMessage]],
) -> None:
    """指定されたエージェントが応答し、履歴を記録すること.

    観点1: 指定されたエージェントが応答すること
    観点2: 入力と応答がエージェントの履歴に保存されること
    """
    # 試験準備
    mocker.patch(
        "assistant_agent.agents.init_chat_model", return_value=fake_chat_model("こんにちは。")
    )
    context = cast(CommonContext, {"history_service": history_store})
    stateful_agent = agents.get_agent(module_name, module_name, context)
    message = HumanMessage("こんにちは")

    # 試験実施
    reply = await receive_reply(stateful_agent, message, _REPLY_TIMEOUT_SECONDS)

    # 結果検証
    # 観点1
    assert reply.text == "こんにちは。"
    # 観点2
    _, records = await history_store.load(module_name)
    assert [row.message for row in records] == [message, reply]


def test_get_agent_02() -> None:
    """未登録のエージェントを指定すると例外を送出すること."""
    # 試験実施、結果検証
    with pytest.raises(ValueError, match="no-such-agent"):
        agents.get_agent("no-such-agent", "no-such-agent", {})


async def test_get_agent_03(
    mocker: MockerFixture,
    history_store: HistoryStore,
    receive_reply: Callable[[StatefulAgent, BaseMessage, float], Awaitable[BaseMessage]],
) -> None:
    """モジュール名とは別の agent_id を履歴の保存先に使うこと.

    観点1: 指定した agent_id の履歴に、入力と応答が保存されること
    観点2: モジュール名の履歴には保存されないこと
    """
    # 試験準備
    mocker.patch(
        "assistant_agent.agents.init_chat_model", return_value=fake_chat_model("こんにちは。")
    )
    context = cast(CommonContext, {"history_service": history_store})
    stateful_agent = agents.get_agent("sample", "custom-id", context)

    # 試験実施
    await receive_reply(stateful_agent, HumanMessage("こんにちは"), _REPLY_TIMEOUT_SECONDS)

    # 結果検証
    # 観点1
    _, records = await history_store.load("custom-id")
    assert len(records) == 2
    # 観点2
    assert await history_store.load("sample") == (None, [])


def test_build_llm_01(mocker: MockerFixture) -> None:
    """チャットモデルを生成して返すこと.

    観点1: init_chat_model() が返したモデルを返すこと
    """
    # 試験準備
    mocker.patch.dict(os.environ, {"AA_GEMINI_API_KEY": "dummy-key"})
    model = mocker.Mock()
    mocker.patch("assistant_agent.agents.init_chat_model", return_value=model)

    # 試験実施
    result = agents.build_llm()

    # 結果検証
    # 観点1
    assert result is model


def test_build_stateless_agent_01(mocker: MockerFixture, isolated_profile_dir: Path) -> None:
    """グラフがエージェント固有の作業領域とスキル領域を使い、共通の指示を結合すること.

    観点1: "/" 配下への書き込みが agent_id 固有のディレクトリに保存されること
    観点2: "/skills/" 配下への書き込みが agent_id 固有の skills ディレクトリに保存されること
    観点3: system_prompt が、引数のプロンプトの後ろに共通のガイドラインを結合したものであること
    """
    # 試験準備
    mocker.patch("assistant_agent.agents.init_chat_model", return_value=fake_chat_model())
    create_graph = mocker.spy(agents, "create_deep_agent")

    # 試験実施
    agents.build_stateless_agent("sample", {}, "システムプロンプト", "SampleAgent")
    backend = create_graph.call_args.kwargs["backend"]
    backend.write("/note.txt", "agent-scoped")
    backend.write("/skills/note.txt", "skill-scoped")

    # 結果検証
    # 観点1
    assert (isolated_profile_dir / "agent_sample" / "note.txt").read_text() == "agent-scoped"
    # 観点2
    skill_note = isolated_profile_dir / "agent_sample" / "skills" / "note.txt"
    assert skill_note.read_text() == "skill-scoped"
    # 観点3
    system_prompt = create_graph.call_args.kwargs["system_prompt"]
    assert system_prompt == f"システムプロンプト\n\n{agents.COMMON_GUIDELINE}"
