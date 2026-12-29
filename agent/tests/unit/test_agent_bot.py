from pathlib import Path
from types import SimpleNamespace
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
    from assistant_agent.agent_bot import CONFIGS

    ctx = ContextRegistry.build(store_conn=store_conn, config=CONFIGS["SAMPLE"])

    # 結果検証
    assert "dispatcher_service" in ctx
    assert "discord_services" in ctx
    assert "history_service" in ctx


async def test_init_harness_01(mocker: MockerFixture, tmp_path: Path) -> None:
    """接続準備、テーブル作成、検索準備を入力受付前に順に行い、Agent を返すこと.

    観点1: DB 接続、コンテキストの構築、Dispatcher と会話履歴のテーブル作成、検索準備、
        Discord の起動の順に行うこと
    観点2: 構築したコンテキストを get_agent() に渡すこと
    観点3: StatefulAgent がラップする Agent を返すこと
    """
    # 試験準備
    from assistant_agent import agent_bot

    mocks = _prepare(mocker, tmp_path, ["sample"])
    startup = mocker.Mock()
    startup.attach_mock(mocks.connector.connect, "connect")
    startup.attach_mock(mocks.build_context, "build_context")
    startup.attach_mock(mocks.dispatcher.setup, "setup_dispatcher")
    startup.attach_mock(mocks.history.setup, "setup_history")
    startup.attach_mock(mocks.retriever.initialize, "initialize_retriever")
    startup.attach_mock(mocks.discords["sample"].start, "start_discord")

    # 試験実施、結果検証
    async with agent_bot.init_harness("SAMPLE") as result:
        # 観点1: DB 接続、コンテキスト構築、テーブル作成、検索準備、Discord の起動の順に行うこと
        assert startup.mock_calls == [
            mocker.call.connect(),
            mocker.call.build_context(
                store_conn=mocks.connector, config=agent_bot.CONFIGS["SAMPLE"]
            ),
            mocker.call.setup_dispatcher(["sample"]),
            mocker.call.setup_history(),
            mocker.call.initialize_retriever(),
            mocker.call.start_discord(),
        ]
        # 観点2: 構築したコンテキストを get_agent() に渡すこと
        mocks.get_agent.assert_called_once_with(
            "sample", "sample", mocks.build_context.return_value
        )
        # 観点3: StatefulAgent がラップする Agent を返すこと
        assert result == [mocks.statefuls[0].agent]


async def test_init_harness_02(mocker: MockerFixture, tmp_path: Path) -> None:
    """複数のエージェントを共有の context で起動し、停止時は推論の終了後に Discord を閉じること.

    観点1: 各エージェントの get_agent() が、agent_id と同じ共有 context で呼ばれ、
        build() に渡した config の agent_id と一致すること
    観点2: Dispatcher のテーブル作成が全 agent_id で1回、会話履歴と検索の準備が各1回であること
    観点3: DispatcherChannel が全 agent_id で1つだけ作られ、各 Discord が開始されること。
        戻り値が config の agent_id の順であること
    観点4: 終了時、Dispatcher の停止、エージェントごとの停止と推論終了待ち（停止が先）、
        全 Discord の停止の順になること
    観点5: ログ書式に agent_id が含まれないこと
    観点6: ログファイルが固定名 solbot.log で作られること
    """
    # 試験準備
    from assistant_agent import agent_bot

    mocks = _prepare(mocker, tmp_path, ["holo", "rune"])

    # 試験実施
    async with agent_bot.init_harness("MULTI") as result:
        # 結果検証
        # 観点1: 各エージェントの get_agent() が、agent_id と同じ共有 context で呼ばれること
        config = mocks.build_context.call_args.kwargs["config"]
        assert config.mode == "MULTI"
        assert list(config.agents) == ["holo", "rune"]
        context = mocks.build_context.return_value
        assert mocks.get_agent.call_args_list == [
            mocker.call("holo", "holo", context),
            mocker.call("rune", "rune", context),
        ]
        # 観点2: Dispatcher のテーブル作成が全 agent_id で1回、会話履歴と検索の準備が各1回
        mocks.dispatcher.setup.assert_awaited_once_with(["holo", "rune"])
        mocks.history.setup.assert_awaited_once_with()
        mocks.retriever.initialize.assert_awaited_once_with()
        # 観点3: DispatcherChannel が1つだけ作られ、各 Discord が開始され、戻り値が config の順
        mocks.dispatcher_cls.assert_called_once()
        assert mocks.dispatcher_cls.call_args.kwargs["agent_ids"] == ["holo", "rune"]
        for discord in mocks.discords.values():
            discord.start.assert_called_once_with()
        assert result == [stateful.agent for stateful in mocks.statefuls]

    # 観点4: 終了時、Dispatcher、エージェントごとの停止と推論終了待ち、全 Discord の停止の順
    events = mocks.events
    assert len(events) == 7
    assert events[0] == "dispatcher_stop"
    assert {event.split(":")[0] for event in events[1:5]} == {"stop", "wait"}
    for agent_id in ("holo", "rune"):
        assert events.index(f"wait:{agent_id}") == events.index(f"stop:{agent_id}") + 1
    assert sorted(events[5:]) == ["discord_stop:holo", "discord_stop:rune"]
    # 観点5: ログ書式に agent_id が含まれないこと
    log_format = mocks.basic_config.call_args.kwargs["format"]
    assert "holo" not in log_format
    assert "rune" not in log_format
    # 観点6: ログファイルが固定名 solbot.log で作られること
    assert [path.name for path in tmp_path.iterdir()] == ["solbot.log"]


async def test_init_harness_03(mocker: MockerFixture, tmp_path: Path) -> None:
    """Discord のトークンが無いエージェントも、Discord なしで起動すること.

    観点1: discord_services に無い agent_id のエージェントも起動し、戻り値に含まれること
    観点2: discord_services にある DiscordService のみが開始・停止され、無い agent_id の
        Discord は開始も停止もされないこと
    """
    # 試験準備
    from assistant_agent import agent_bot

    mocks = _prepare(mocker, tmp_path, ["holo", "rune"])
    without_token = mocks.discords.pop("rune")

    # 試験実施
    async with agent_bot.init_harness("MULTI") as result:
        # 結果検証
        # 観点1: discord_services に無い agent_id のエージェントも起動し、戻り値に含まれること
        assert result == [stateful.agent for stateful in mocks.statefuls]
        mocks.statefuls[1].start.assert_called_once_with()
        # 観点2: 開始されるのは discord_services にある DiscordService のみであること
        mocks.discords["holo"].start.assert_called_once_with()
        without_token.start.assert_not_called()

    # 観点2: 停止されるのも discord_services にある DiscordService のみであること
    assert "discord_stop:holo" in mocks.events
    assert "discord_stop:rune" not in mocks.events


def _prepare(mocker: MockerFixture, tmp_path: Path, agent_ids: list[str]) -> SimpleNamespace:
    """init_harness の外部依存（DB、mlflow、ログ、エージェント）をモックし、検証用のモックを返す.

    events には、終了時に呼ばれた停止処理の名前が呼ばれた順に記録される。
    """
    from assistant_agent import agent_bot

    events: list[str] = []
    mocker.patch.dict(agent_bot.os.environ, {"AA_PG_CONNECTION_STRING": "postgresql://host/db"})
    mocker.patch("assistant_agent.agent_bot.LOG_DIR", str(tmp_path))
    mocker.patch("assistant_agent.agent_bot.mlflow")
    basic_config = mocker.patch("assistant_agent.agent_bot.logging.basicConfig")

    connector = mocker.patch("assistant_agent.agent_bot.PostgresStoreConnector").return_value
    connector.__aenter__.return_value = connector
    dispatcher_cls = mocker.patch("assistant_agent.agent_bot.DispatcherChannel")
    dispatcher_cls.return_value.stop.side_effect = lambda: events.append("dispatcher_stop")

    statefuls = []
    discords = {}
    for agent_id in agent_ids:
        stateful = mocker.Mock()
        stateful.stop.side_effect = lambda agent_id=agent_id: events.append(f"stop:{agent_id}")
        stateful.wait_until_stopped = mocker.AsyncMock(
            side_effect=lambda agent_id=agent_id: events.append(f"wait:{agent_id}")
        )
        statefuls.append(stateful)
        discords[agent_id] = mocker.Mock(
            stop=mocker.AsyncMock(
                side_effect=lambda agent_id=agent_id: events.append(f"discord_stop:{agent_id}")
            )
        )
    get_agent = mocker.patch("assistant_agent.agents.get_agent", side_effect=statefuls)

    dispatcher = mocker.Mock(setup=mocker.AsyncMock())
    history = mocker.Mock(setup=mocker.AsyncMock())
    retriever = mocker.Mock(initialize=mocker.AsyncMock())
    build_context = mocker.patch.object(
        ContextRegistry,
        "build",
        return_value={
            "dispatcher_service": dispatcher,
            "history_service": history,
            "obsidian_retriever": retriever,
            "discord_services": discords,
        },
    )
    return SimpleNamespace(
        events=events,
        connector=connector,
        dispatcher_cls=dispatcher_cls,
        statefuls=statefuls,
        discords=discords,
        get_agent=get_agent,
        dispatcher=dispatcher,
        history=history,
        retriever=retriever,
        build_context=build_context,
        basic_config=basic_config,
    )
