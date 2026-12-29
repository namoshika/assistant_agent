import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import inspect

from assistant_agent.services.history import HistoryService
from assistant_agent.store import PostgresStoreConnector


@pytest.fixture()
def history(pg_entity_history: type, pg_conn: PostgresStoreConnector) -> HistoryService:
    """テスト専用テーブルを使う履歴サービスを返す."""
    return HistoryService(pg_entity_history, pg_conn.get_engine())


@pytest.mark.integration
async def test_append_01(history: HistoryService) -> None:
    """メッセージの順序、型、エージェント単位の分離を保ち、保存した行を返すこと.

    観点1: append() した順に load() がメッセージを返し、tool_calls を持つ AIMessage、
        ToolMessage も復元されること
    観点2: 別の agent_id の履歴が混ざらないこと
    観点3: 履歴の無い agent_id では (None, []) を返すこと
    観点4: append() が保存した行を追記した順に返し、その history_id が load() の結果と
        一致すること
    """
    # 試験準備
    messages = [
        HumanMessage("検索してください"),
        AIMessage("", tool_calls=[{"name": "lookup", "args": {"query": "予定"}, "id": "lookup-1"}]),
        ToolMessage("検索結果", tool_call_id="lookup-1"),
        AIMessage("見つかりました"),
    ]

    # 試験実施
    first_appended = await history.append("sample", messages[:2])
    other_message = HumanMessage("別の履歴")
    await history.append("other", [other_message])
    second_appended = await history.append("sample", messages[2:])

    # 結果検証
    # 観点1
    summary, records = await history.load("sample")
    assert summary is None
    assert [row.message for row in records] == messages

    # 観点2
    _, other = await history.load("other")
    assert [row.message for row in other] == [other_message]

    # 観点3: 履歴の無い agent_id では (None, []) を返すこと
    assert await history.load("unknown") == (None, [])

    # 観点4: append() が保存した行を追記した順に返し、その history_id が load() の結果と一致すること
    appended = [*first_appended, *second_appended]
    assert [row.message for row in appended] == messages
    assert [row.history_id for row in appended] == [row.history_id for row in records]


@pytest.mark.integration
async def test_add_summary_01(history: HistoryService) -> None:
    """最新の要約とその対象範囲より後のメッセージを返すこと.

    観点1: add_summary() 後の load() が、要約と covered_until より後のメッセージを返すこと
    観点2: 2回目の add_summary() 後は、load() の要約が2回目の要約になること
    """
    # 試験準備
    messages = [HumanMessage(f"入力 {n}") for n in range(3)]
    first_summary = HumanMessage("最初の要約")
    second_summary = HumanMessage("更新した要約")
    records = await history.append("sample", messages)

    # 試験実施、結果検証
    # 観点1
    await history.add_summary("sample", first_summary, records[0].history_id)
    summary, loaded = await history.load("sample")
    assert summary == first_summary
    assert [row.message for row in loaded] == messages[1:]

    # 観点2
    await history.add_summary("sample", second_summary, records[1].history_id)
    summary, loaded = await history.load("sample")
    assert summary == second_summary
    assert [row.message for row in loaded] == [messages[2]]


@pytest.mark.integration
async def test_setup_01(
    history: HistoryService, pg_entity_history: type, pg_conn: PostgresStoreConnector
) -> None:
    """テーブルを作成し、すでに存在していても呼び出せること.

    観点1: setup() でテーブルが作成され、2回呼んでも例外にならないこと
    """
    # 試験準備
    engine = pg_conn.get_engine()
    table = pg_entity_history.__table__
    async with engine.begin() as conn:
        await conn.run_sync(table.drop)

    # 試験実施
    await history.setup()
    await history.setup()

    # 結果検証
    # 観点1
    async with engine.connect() as conn:
        assert await conn.run_sync(
            lambda sync_conn: inspect(sync_conn).has_table(table.name, schema=table.schema)
        )
