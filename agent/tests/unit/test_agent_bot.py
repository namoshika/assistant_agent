from pathlib import Path
from unittest.mock import MagicMock

from pytest_mock import MockerFixture

from assistant_agent.store import PostgresStoreConnector
from assistant_agent.utils.context import ContextRegistry


def test_context_registry_includes_services_01() -> None:
    """agent_bot import 済み状態で ContextRegistry.build() が全 factory を含む context を返すこと.

    登録発火 import の移設漏れがあると build() が空 dict を返す（例外にはならない）ため、
    実際にキーが存在することを確認する。
    """
    # 試験準備
    store_conn = MagicMock(spec=PostgresStoreConnector)

    # 試験実施
    import assistant_agent.agent_bot  # noqa: F401  登録発火 import の実行を保証するため

    ctx = ContextRegistry.build(store_conn=store_conn)

    # 結果検証
    assert "dispatcher_service" in ctx
    assert "discord_service" in ctx


async def test_init_harness_01(mocker: MockerFixture, tmp_path: Path) -> None:
    """接続準備、テーブル作成、検索準備を入力受付前に順に行うこと."""
    # 試験準備
    from assistant_agent import agent_bot

    mocker.patch.dict(agent_bot.os.environ, {"AA_PG_CONNECTION_STRING": "postgresql://host/db"})
    mocker.patch("assistant_agent.agent_bot.LOG_DIR", str(tmp_path))
    mocker.patch("assistant_agent.agent_bot.mlflow")
    connector = mocker.patch("assistant_agent.agent_bot.PostgresStoreConnector").return_value
    connector.__aenter__.return_value = connector
    mocker.patch("assistant_agent.agent_bot.PostgresSaver")
    mocker.patch("assistant_agent.agent_bot.PostgresStore")
    mocker.patch("assistant_agent.agent_bot.DispatcherChannel")
    mocker.patch("assistant_agent.agent_bot.find_latest_thread_id")
    mocker.patch("assistant_agent.agent_bot.init_chat_model")
    agent = mocker.patch("assistant_agent.agents.get_agent").return_value
    agent.wait_until_stopped = mocker.AsyncMock()
    mocker.patch("assistant_agent.agents.get_lc_agent")
    dispatcher = mocker.Mock()
    retriever = mocker.Mock()
    discord = mocker.Mock(stop=mocker.AsyncMock())
    build_context = mocker.patch.object(
        ContextRegistry,
        "build",
        return_value={
            "dispatcher_service": dispatcher,
            "obsidian_retriever": retriever,
            "discord_service": discord,
        },
    )
    startup = mocker.Mock()
    startup.attach_mock(connector.connect, "connect")
    startup.attach_mock(build_context, "build_context")
    startup.attach_mock(dispatcher.setup, "setup")
    startup.attach_mock(retriever.initialize, "initialize")
    startup.attach_mock(discord.start, "start")

    # 試験実施、結果検証
    async with agent_bot.init_harness("sample", "test-agent"):
        assert startup.mock_calls == [
            mocker.call.connect(),
            mocker.call.build_context(store_conn=connector),
            mocker.call.setup("test-agent"),
            mocker.call.initialize(),
            mocker.call.start(),
        ]
