from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage

import assistant_agent.tools.dispatcher as tools
from assistant_agent.services.dispatcher import Dispatch, DispatcherService
from tests.helpers import fake_chat_model


async def test_dispatcher_invoke_at_01():
    """ツール dispatcher_invoke_at が DispatcherService.invoke() を正しい引数で呼ぶことを確認.

    観点1: agent_id、content、datetime を含む形で単発予定として invoke() が呼ばれること
    観点2: invoke() の戻り値（Dispatch）の文字列表現が LLM への ToolMessage に含まれること
    観点3: naive datetime を渡した場合、JST とみなして UTC に変換した状態で invoke() が呼ばれること
    """
    # 試験準備
    m_service = MagicMock(spec=DispatcherService)
    at_jst_naive = datetime(2026, 7, 30, 9, 0, 0, tzinfo=UTC).replace(tzinfo=None)
    expected_at_utc = datetime(2026, 7, 30, 0, 0, 0, tzinfo=UTC)
    m_service.invoke.return_value = Dispatch(
        dispatch_id="dispatch-1",
        agent_id="test-agent",
        prompt="おはよう",
        interval_seconds=DispatcherService.ONE_SHOT,
        run_at=expected_at_utc,
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "dispatcher_invoke_at",
                "args": {"prompt": "おはよう", "at": at_jst_naive.isoformat()},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.dispatcher_invoke_at],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="来週の9時に伝えて")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点1: agent_id、content、datetime を含む形で単発予定として invoke() が呼ばれること
    m_service.invoke.assert_awaited_once()
    agent_id, prompt, called_at, interval_seconds = m_service.invoke.call_args[0]
    assert agent_id == "test-agent"
    assert prompt == "おはよう"
    assert interval_seconds == DispatcherService.ONE_SHOT
    # 観点2: invoke() の戻り値（Dispatch）の文字列表現が LLM への ToolMessage に含まれること
    tool_message = result["messages"][2]
    assert "dispatch-1" in tool_message.content
    # 観点3: naive datetime を JST とみなし、UTC に変換して invoke() に渡すこと
    assert called_at == expected_at_utc


async def test_dispatcher_invoke_at_02():
    """不正な日時文字列を渡した場合、Pydantic の検証で弾かれることを確認.

    観点1（R017）: DispatcherService.invoke() が呼ばれず、ToolMessage がエラー内容を
      含んで返ること
    """
    # 試験準備
    m_service = MagicMock(spec=DispatcherService)
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "dispatcher_invoke_at",
                "args": {"prompt": "おはよう", "at": "明日の9時"},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.dispatcher_invoke_at],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="明日の9時に伝えて")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点1: DispatcherService.invoke() が呼ばれず、ToolMessage がエラー内容を含んで返ること
    m_service.invoke.assert_not_awaited()
    tool_message = result["messages"][2]
    assert tool_message.status == "error"


async def test_dispatcher_invoke_delay_01():
    """ツール dispatcher_invoke_delay が DispatcherService.invoke() を正しく呼ぶことを確認.

    観点1: agent_id、content とともに、delay_value, delay_unit から換算した at、
      interval_value, interval_unit から換算した interval_seconds を伴って invoke() が
      呼ばれ、戻り値（Dispatch）の文字列表現が LLM への ToolMessage に含まれること
    観点2: 引数を省略した場合は既定値（delay_value=10, delay_unit=SECONDS,
      interval_value=0, interval_unit=MINUTES）相当の at, interval_seconds（ONE_SHOT）で
      呼ばれること
    """
    # 試験準備
    m_service = MagicMock(spec=DispatcherService)
    m_service.invoke.return_value = Dispatch(
        dispatch_id="dispatch-1",
        agent_id="test-agent",
        prompt="こんにちは",
        interval_seconds=10,
        run_at=datetime(2026, 7, 30, 9, 0, 0, tzinfo=UTC),
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "dispatcher_invoke_delay",
                "args": {
                    "prompt": "こんにちは",
                    "delay_value": 5,
                    "delay_unit": "MINUTES",
                    "interval_value": 10,
                    "interval_unit": "SECONDS",
                },
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.dispatcher_invoke_delay],
    )
    before_call = datetime.now(UTC)

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="5分後に伝えて")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点1: 換算した at、interval_seconds で invoke() が呼ばれ、戻り値が ToolMessage に含まれること
    m_service.invoke.assert_awaited_once()
    agent_id, prompt, called_at, called_interval_seconds = m_service.invoke.call_args[0]
    assert agent_id == "test-agent"
    assert prompt == "こんにちは"
    assert abs((called_at - (before_call + timedelta(minutes=5))).total_seconds()) < 5
    assert called_interval_seconds == 10
    tool_message = result["messages"][2]
    assert "dispatch-1" in tool_message.content

    # 試験準備
    m_service.invoke.reset_mock()
    ai_msg_default = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "dispatcher_invoke_delay",
                "args": {"prompt": "今すぐ伝えて"},
                "id": "2",
                "type": "tool_call",
            }
        ],
    )
    agent_default = create_agent(
        model=fake_chat_model(ai_msg_default, "完了しました。"),
        tools=[tools.dispatcher_invoke_delay],
    )
    before_default_call = datetime.now(UTC)

    # 試験実施
    result_default = await agent_default.ainvoke(
        {"messages": [HumanMessage(content="今すぐ伝えて")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点2: 引数を省略した場合は既定値相当の at、interval_seconds で呼ばれること
    _, _, called_at_default, called_interval_seconds_default = m_service.invoke.call_args[0]
    assert (
        abs((called_at_default - (before_default_call + timedelta(seconds=10))).total_seconds()) < 5
    )
    assert called_interval_seconds_default == DispatcherService.ONE_SHOT
    tool_message_default = result_default["messages"][2]
    assert "dispatch-1" in tool_message_default.content


async def test_dispatcher_cancel_01():
    """ツール dispatcher_cancel が DispatcherService.cancel_dispatch() を呼ぶことを確認.

    観点1: agent_id、dispatch_id とともに呼ばれること
    観点2: cancel_dispatch() の戻り値（True/False）が content には人間可読な文言
      （"Success"/"Failure"）として、artifact には bool そのものが返ること
    """
    # 試験準備
    m_service = MagicMock(spec=DispatcherService)
    m_service.cancel_dispatch.return_value = True
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "dispatcher_cancel",
                "args": {"dispatch_id": "dispatch-1"},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.dispatcher_cancel],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="予定を消して")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点1: agent_id、dispatch_id とともに呼ばれること
    m_service.cancel_dispatch.assert_awaited_once_with("test-agent", "dispatch-1")
    # 観点2: 戻り値が content には人間可読な文言、artifact には bool として返ること
    tool_message = result["messages"][2]
    assert tool_message.content == "Success"
    assert tool_message.artifact is True

    # 試験準備
    m_service.cancel_dispatch.reset_mock(return_value=True)
    m_service.cancel_dispatch.return_value = False
    ai_msg_missing = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "dispatcher_cancel",
                "args": {"dispatch_id": "not-exist"},
                "id": "2",
                "type": "tool_call",
            }
        ],
    )
    agent_missing = create_agent(
        model=fake_chat_model(ai_msg_missing, "完了しました。"),
        tools=[tools.dispatcher_cancel],
    )

    # 試験実施
    result_missing = await agent_missing.ainvoke(
        {"messages": [HumanMessage(content="予定を消して")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点2: 戻り値が content には人間可読な文言、artifact には bool として返ること
    tool_message_missing = result_missing["messages"][2]
    assert tool_message_missing.content == "Failure"
    assert tool_message_missing.artifact is False


async def test_dispatcher_get_01():
    """ツール dispatcher_get が DispatcherService.get_dispatch() の結果を整形して返すことを確認.

    観点1: agent_id、dispatch_id とともに get_dispatch() が呼ばれ、結果の文字列表現が返ること
    観点2: 100文字を超えるメッセージ内容が切り詰められず全文含まれること
    """
    # 試験準備
    long_content = "あ" * 150
    m_service = MagicMock(spec=DispatcherService)
    m_service.get_dispatch.return_value = Dispatch(
        dispatch_id="dispatch-1",
        agent_id="test-agent",
        prompt=long_content,
        interval_seconds=DispatcherService.ONE_SHOT,
        run_at=datetime(2026, 7, 30, 9, 0, 0, tzinfo=UTC),
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "dispatcher_get",
                "args": {"dispatch_id": "dispatch-1"},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.dispatcher_get],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="dispatch-1 の予定を見せて")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点1: agent_id、dispatch_id とともに get_dispatch() が呼ばれ、結果の文字列表現が返ること
    m_service.get_dispatch.assert_awaited_once_with("test-agent", "dispatch-1")
    tool_message = result["messages"][2]
    assert "dispatch-1" in tool_message.content
    # 観点2: 100文字を超えるメッセージ内容が切り詰められず全文含まれること
    assert long_content in tool_message.content


async def test_dispatcher_get_02():
    """get_dispatch() が None を返す場合の挙動を確認.

    観点1: 見つからない旨を示す文字列が返り、例外が送出されないこと
    """
    # 試験準備
    m_service = MagicMock(spec=DispatcherService)
    m_service.get_dispatch.return_value = None
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "dispatcher_get",
                "args": {"dispatch_id": "not-exist"},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.dispatcher_get],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="not-exist の予定を見せて")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点1: 見つからない旨を示す文字列が返り、例外が送出されないこと
    tool_message = result["messages"][2]
    assert tool_message.status != "error"
    assert tool_message.content


async def test_dispatcher_list_01():
    """ツール dispatcher_list が DispatcherService.list_dispatch() の結果を整形して返すことを確認.

    観点1: agent_id とともに list_dispatch() が呼ばれ、結果が dispatch_id、繰り返し間隔、
      次回発火時刻、メッセージ内容を含む文字列として返ること
    観点2: 予定が0件のときもその旨が返ること
    観点3: 1件あたりの表示が100文字を超える場合、切り詰められること
    観点4: interval_seconds が ONE_SHOT の予定は "once"、それ以外は "every Ns" 等の
      人間可読な表現になり、-1s のような内部表現が出力に現れないこと
    """
    # 試験準備
    long_content = "あ" * 400
    m_service = MagicMock(spec=DispatcherService)
    m_service.list_dispatch.return_value = [
        Dispatch(
            dispatch_id="dispatch-1",
            agent_id="test-agent",
            prompt=long_content,
            interval_seconds=-1,
            run_at=datetime(2026, 7, 30, 9, 0, 0, tzinfo=UTC),
        ),
        Dispatch(
            dispatch_id="dispatch-2",
            agent_id="test-agent",
            prompt="定期連絡",
            interval_seconds=30,
            run_at=datetime(2026, 7, 30, 9, 5, 0, tzinfo=UTC),
        ),
    ]
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "dispatcher_list", "args": {}, "id": "1", "type": "tool_call"}],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.dispatcher_list],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="予定一覧を見せて")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点1: list_dispatch() の結果が、ID、間隔、次回時刻、内容を含む文字列で返ること
    m_service.list_dispatch.assert_awaited_once_with("test-agent")
    tool_message = result["messages"][2]
    assert "dispatch-1" in tool_message.content
    assert "dispatch-2" in tool_message.content
    # 観点3: 1件あたりの表示が100文字を超える場合、切り詰められること
    assert long_content not in tool_message.content
    expected_item = m_service.list_dispatch.return_value[0].to_str(False)
    assert expected_item in tool_message.content
    # 観点4: ONE_SHOT は "once"、それ以外は "every Ns" 等で表され、内部表現が出ないこと
    assert "once" in tool_message.content
    assert "every 30s" in tool_message.content
    assert "-1s" not in tool_message.content

    # 試験準備
    m_service.list_dispatch.reset_mock(return_value=True)
    m_service.list_dispatch.return_value = []
    ai_msg_empty = AIMessage(
        content="",
        tool_calls=[{"name": "dispatcher_list", "args": {}, "id": "2", "type": "tool_call"}],
    )
    agent_empty = create_agent(
        model=fake_chat_model(ai_msg_empty, "完了しました。"),
        tools=[tools.dispatcher_list],
    )

    # 試験実施
    result_empty = await agent_empty.ainvoke(
        {"messages": [HumanMessage(content="予定一覧を見せて")]},
        config={"configurable": {"thread_id": "thread-1"}},
        context={"dispatcher_service": m_service, "agent_id": "test-agent"},
    )

    # 結果検証
    # 観点2: 予定が0件のときもその旨が返ること
    tool_message_empty = result_empty["messages"][2]
    assert tool_message_empty.content
