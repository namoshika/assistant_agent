from unittest.mock import MagicMock

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

import assistant_agent.tools.discord as tools
from assistant_agent.services.discord import DiscordIncomingMessage, DiscordService
from tests.helpers import fake_chat_model


def test_discord_get_messages_01():
    """指定チャンネルの直近メッセージ一覧を取得できるか確認.

    観点1（R013・R014）: service.get_messages(channel_id, limit) が正しい引数で呼ばれること
    観点2: 取得した各メッセージの内容が ToolMessage.content に含まれること
        （装飾的な書式は試験範囲外とする）
    観点3: ToolMessage.artifact が service.get_messages() の返り値と一致すること
    観点4: ToolMessage.content にチャンネル ID が含まれること
    """
    # 試験準備
    messages = [
        DiscordIncomingMessage(
            guild_id=999,
            channel_id=111,
            message_id=1,
            author_id=222,
            author_name="Some User",
            is_owned=False,
            created_at="2026-08-01T21:34:56+09:00",
            content="こんにちは",
        ),
        DiscordIncomingMessage(
            guild_id=999,
            channel_id=111,
            message_id=2,
            author_id=222,
            author_name="Some User",
            is_owned=False,
            created_at="2026-08-01T21:35:00+09:00",
            content="よろしくお願いします",
        ),
    ]
    m_service = MagicMock(spec=DiscordService)
    m_service.run_on_event_loop = MagicMock(return_value=messages)
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "discord_get_messages",
                "args": {"channel_id": "111", "limit": 5},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.discord_get_messages],
    )

    # 試験実施
    result = agent.invoke(
        {"messages": [HumanMessage(content="直近のメッセージを見せて")]},
        context={"discord_services": {"agent": m_service}, "agent_id": "agent"},
    )

    # 結果検証
    # 観点1: service.get_messages(channel_id, limit) が正しい引数で呼ばれること
    m_service.run_on_event_loop.assert_called_once_with(m_service.get_messages, 111, 5)
    # 観点2: 取得した各メッセージの内容が ToolMessage.content に含まれること
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "こんにちは" in tool_msg.content
    assert "よろしくお願いします" in tool_msg.content
    # 観点3: ToolMessage.artifact が service.get_messages() の返り値と一致すること
    assert tool_msg.artifact is messages
    # 観点4: ToolMessage.content にチャンネル ID が含まれること
    assert "111" in tool_msg.content


def test_discord_get_messages_02():
    """引数 limit を省略した場合、既定値 10 で取得されることを確認.

    観点1: service.get_messages(channel_id, limit) が limit=10 で呼ばれること
    """
    # 試験準備
    m_service = MagicMock(spec=DiscordService)
    m_service.run_on_event_loop = MagicMock(return_value=[])
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "discord_get_messages",
                "args": {"channel_id": "111"},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.discord_get_messages],
    )

    # 試験実施
    agent.invoke(
        {"messages": [HumanMessage(content="直近のメッセージを見せて")]},
        context={"discord_services": {"agent": m_service}, "agent_id": "agent"},
    )

    # 結果検証
    # 観点1
    m_service.run_on_event_loop.assert_called_once_with(m_service.get_messages, 111, 10)


def test_discord_get_messages_03():
    """取得に失敗した場合、エラーであることと原因がエージェントへ伝わることを確認.

    観点1: ToolMessage の内容に例外の型名と内容が含まれること
    """
    # 試験準備、試験実施
    tool_msg = _run_failing_tool(
        tools.discord_get_messages,
        {"channel_id": "111", "limit": 5},
        RuntimeError("接続できません"),
    )

    # 結果検証
    # 観点1
    assert "RuntimeError" in tool_msg.content
    assert "接続できません" in tool_msg.content


def test_discord_send_message_01():
    """指定チャンネルへメッセージを投稿できるか確認.

    観点1（R013・R014）: service.send_message(channel_id, content, suppress_embeds) が
        正しい引数で呼ばれること
    観点2: 投稿完了を示す ToolMessage が返ること
    観点3: agent_id に対応しないサービスは呼ばれないこと
    """
    # 試験準備
    m_service = MagicMock(spec=DiscordService)
    m_service.run_on_event_loop = MagicMock()
    m_other = MagicMock(spec=DiscordService)
    m_other.run_on_event_loop = MagicMock()
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "discord_send_message",
                "args": {"channel_id": "111", "content": "hello", "suppress_embeds": True},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.discord_send_message],
    )

    # 試験実施
    result = agent.invoke(
        {"messages": [HumanMessage(content="投稿して")]},
        context={
            "discord_services": {"agent": m_service, "other": m_other},
            "agent_id": "agent",
        },
    )

    # 結果検証
    # 観点1: service.send_message(channel_id, content, suppress_embeds) が正しい引数で呼ばれること
    m_service.run_on_event_loop.assert_called_once_with(
        m_service.send_message, 111, "hello", suppress_embeds=True
    )
    # 観点2: 投稿完了を示す ToolMessage が返ること
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.content == "Message sent successfully."
    # 観点3: agent_id に対応しないサービスは呼ばれないこと
    m_other.run_on_event_loop.assert_not_called()


def test_discord_send_message_02():
    """投稿に失敗した場合、エラーであることと原因がエージェントへ伝わることを確認.

    観点1: ToolMessage の内容に例外の型名と内容が含まれること
    観点2: メッセージの無い例外でも、内容が空にならず型名が含まれること
    """
    # 試験準備、試験実施
    args = {"channel_id": "111", "content": "hello"}
    with_message = _run_failing_tool(
        tools.discord_send_message, args, RuntimeError("接続できません")
    )
    without_message = _run_failing_tool(tools.discord_send_message, args, AssertionError())

    # 結果検証
    # 観点1
    assert "RuntimeError" in with_message.content
    assert "接続できません" in with_message.content
    # 観点2
    assert "AssertionError" in without_message.content


def test_discord_mention_user_01():
    """指定チャンネルでユーザーへメンション付き投稿ができるか確認.

    観点1（R013・R014）: service.mention_user(channel_id, user_id, content, suppress_embeds) が
        正しい引数で呼ばれること
    観点2: 投稿完了を示す ToolMessage が返ること
    """
    # 試験準備
    m_service = MagicMock(spec=DiscordService)
    m_service.run_on_event_loop = MagicMock()
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "discord_mention_user",
                "args": {
                    "channel_id": "111",
                    "user_id": "222",
                    "content": "hello",
                    "suppress_embeds": True,
                },
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.discord_mention_user],
    )

    # 試験実施
    result = agent.invoke(
        {"messages": [HumanMessage(content="メンションして投稿して")]},
        context={"discord_services": {"agent": m_service}, "agent_id": "agent"},
    )

    # 結果検証
    # 観点1: service.mention_user() が正しい引数で呼ばれること
    m_service.run_on_event_loop.assert_called_once_with(
        m_service.mention_user, 111, 222, "hello", suppress_embeds=True
    )
    # 観点2: 投稿完了を示す ToolMessage が返ること
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.content == "Message sent successfully."


def test_discord_mention_user_02():
    """メンション付きの投稿に失敗した場合、エラーであることと原因がエージェントへ伝わることを確認.

    観点1: ToolMessage の内容に例外の型名と内容が含まれること
    観点2: メッセージの無い例外でも、内容が空にならず型名が含まれること
    """
    # 試験準備、試験実施
    args = {"channel_id": "111", "user_id": "222", "content": "hello"}
    with_message = _run_failing_tool(
        tools.discord_mention_user, args, RuntimeError("接続できません")
    )
    without_message = _run_failing_tool(tools.discord_mention_user, args, AssertionError())

    # 結果検証
    # 観点1
    assert "RuntimeError" in with_message.content
    assert "接続できません" in with_message.content
    # 観点2
    assert "AssertionError" in without_message.content


def test_discord_reply_message_01():
    """指定メッセージへ返信できるか確認.

    観点1（R013・R014）: service.reply_message(channel_id, message_id, content, suppress_embeds) が
        正しい引数で呼ばれること
    観点2: 投稿完了を示す ToolMessage が返ること
    """
    # 試験準備
    m_service = MagicMock(spec=DiscordService)
    m_service.run_on_event_loop = MagicMock()
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "discord_reply_message",
                "args": {
                    "channel_id": "111",
                    "message_id": "333",
                    "content": "hello",
                    "suppress_embeds": True,
                },
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.discord_reply_message],
    )

    # 試験実施
    result = agent.invoke(
        {"messages": [HumanMessage(content="返信して")]},
        context={"discord_services": {"agent": m_service}, "agent_id": "agent"},
    )

    # 結果検証
    # 観点1: service.reply_message() が正しい引数で呼ばれること
    m_service.run_on_event_loop.assert_called_once_with(
        m_service.reply_message, 111, 333, "hello", suppress_embeds=True
    )
    # 観点2: 投稿完了を示す ToolMessage が返ること
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.content == "Message sent successfully."


def test_discord_reply_message_02():
    """返信に失敗した場合、エラーであることと原因がエージェントへ伝わることを確認.

    観点1: ToolMessage の内容に例外の型名と内容が含まれること
    観点2: メッセージの無い例外でも、内容が空にならず型名が含まれること
    """
    # 試験準備、試験実施
    args = {"channel_id": "111", "message_id": "333", "content": "hello"}
    with_message = _run_failing_tool(
        tools.discord_reply_message, args, RuntimeError("接続できません")
    )
    without_message = _run_failing_tool(tools.discord_reply_message, args, AssertionError())

    # 結果検証
    # 観点1
    assert "RuntimeError" in with_message.content
    assert "接続できません" in with_message.content
    # 観点2
    assert "AssertionError" in without_message.content


def _run_failing_tool(tool: BaseTool, args: dict, error: Exception) -> ToolMessage:
    """DiscordService の呼び出しが error で失敗する状態で tool を実行し、ToolMessage を返す."""
    m_service = MagicMock(spec=DiscordService)
    m_service.run_on_event_loop = MagicMock(side_effect=error)
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": tool.name, "args": args, "id": "1", "type": "tool_call"}],
    )
    agent = create_agent(model=fake_chat_model(ai_msg, "完了しました。"), tools=[tool])
    result = agent.invoke(
        {"messages": [HumanMessage(content="実行して")]},
        context={"discord_services": {"agent": m_service}, "agent_id": "agent"},
    )
    return next(m for m in result["messages"] if isinstance(m, ToolMessage))
