import asyncio
import os
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, call

import discord
import pytest
from pytest_mock import MockerFixture

from assistant_agent.config import Config
from assistant_agent.services.discord import (
    DISCORD_CHANNEL_DESCRIPTION,
    DiscordChannel,
    DiscordIncomingMessage,
    DiscordService,
    build,
)
from assistant_agent.utils.absclass import AgentInvocation, Receiver


class TestDiscordService:
    async def test_get_messages_01(self, mocker: MockerFixture):
        """get_messages() が直近メッセージを DiscordIncomingMessage 化して返すことを確認.

        観点1（R002）: history() で取得した discord.Message 群が DiscordIncomingMessage
            （on_message() と同様の変換）のリストとして返ること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        bot_user = MagicMock(spec=discord.ClientUser, id=999)
        client.user = bot_user
        service = DiscordService(token="dummy-token")
        raw_message = MagicMock(spec=discord.Message)
        raw_message.guild = MagicMock(id=111)
        raw_message.channel = MagicMock(id=333)
        raw_message.id = 444
        raw_message.author = MagicMock(spec=discord.Member, id=222, display_name="Other User")
        raw_message.content = "hello"
        raw_message.created_at = datetime(2026, 8, 1, 12, 34, 56, tzinfo=UTC)
        raw_message.reference = None

        async def _history(limit: int):
            yield raw_message

        channel = MagicMock(spec=discord.TextChannel)
        channel.history = _history
        client.get_channel.return_value = channel

        # 試験実施
        result = await service.get_messages(111, limit=5)

        # 結果検証
        # 観点1: history() の discord.Message 群が DiscordIncomingMessage のリストで返ること
        assert result == [
            DiscordIncomingMessage(
                guild_id=111,
                channel_id=333,
                message_id=444,
                author_id=222,
                author_name="Other User",
                is_owned=False,
                created_at="2026-08-01T21:34:56+09:00",
                content="hello",
            )
        ]
        client.get_channel.assert_called_once_with(111)

    async def test_get_messages_02(self, mocker: MockerFixture):
        """テキストチャンネルでない場合、チャンネル ID を含む TypeError を送出することを確認.

        観点1（R002）: get_channel() の戻り値が discord.TextChannel でなければ、チャンネル ID を含む
            メッセージの TypeError が送出されること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        service = DiscordService(token="dummy-token")
        client.get_channel.return_value = MagicMock(spec=discord.VoiceChannel)

        # 試験実施、結果検証
        # 観点1
        with pytest.raises(TypeError, match="111"):
            await service.get_messages(111)

    async def test_send_message_01(self, mocker: MockerFixture):
        """send_message() がメンションなしで channel.send() を呼び、戻り値を返すことを確認.

        観点1: channel.send(content) がメンションなしで呼ばれること
        観点2: channel.send() の戻り値が DiscordIncomingMessage 化されて返ること
        観点3: suppress_embeds を省略した場合、False として channel.send() に渡ること
        観点4: suppress_embeds=True を指定すると、そのまま channel.send() に渡ること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        bot_user = MagicMock(spec=discord.ClientUser, id=999)
        client.user = bot_user
        service = DiscordService(token="dummy-token")
        raw_message = MagicMock(spec=discord.Message)
        raw_message.guild = MagicMock(id=111)
        raw_message.channel = MagicMock(id=333)
        raw_message.id = 444
        raw_message.author = MagicMock(spec=discord.Member, id=222, display_name="Other User")
        raw_message.content = "hello"
        raw_message.created_at = datetime(2026, 8, 1, 12, 34, 56, tzinfo=UTC)
        raw_message.reference = None
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock(return_value=raw_message)
        client.get_channel.return_value = channel

        # 試験実施
        result = await service.send_message(111, "hello")

        # 結果検証
        # 観点1、3
        channel.send.assert_called_once_with("hello", suppress_embeds=False)
        # 観点2
        assert result == DiscordIncomingMessage(
            guild_id=111,
            channel_id=333,
            message_id=444,
            author_id=222,
            author_name="Other User",
            is_owned=False,
            created_at="2026-08-01T21:34:56+09:00",
            content="hello",
        )

        # 試験実施
        channel.send.reset_mock()
        await service.send_message(111, "hello", suppress_embeds=True)

        # 結果検証
        # 観点4: suppress_embeds=True を指定すると、そのまま channel.send() に渡ること
        channel.send.assert_called_once_with("hello", suppress_embeds=True)

    async def test_send_message_02(self, mocker: MockerFixture):
        """指定チャンネルを取得できない場合、チャンネル ID を含む ValueError を送出することを確認.

        観点1: get_channel() の戻り値が None の場合、チャンネル ID を含むメッセージの ValueError が
            送出されること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        service = DiscordService(token="dummy-token")
        client.get_channel.return_value = None

        # 試験実施、結果検証
        # 観点1
        with pytest.raises(ValueError, match="111"):
            await service.send_message(111, "hello")

    async def test_mention_user_01(self, mocker: MockerFixture):
        """mention_user() がメンション形式の文字列を送信し、戻り値を返すことを確認.

        観点1: channel.send() の引数に <@user_id> を含むメンション形式の文字列が渡ること
        観点2: channel.send() の戻り値が DiscordIncomingMessage 化されて返ること
        観点3: suppress_embeds を省略した場合、False として channel.send() に渡ること
        観点4: suppress_embeds=True を指定すると、そのまま channel.send() に渡ること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        bot_user = MagicMock(spec=discord.ClientUser, id=999)
        client.user = bot_user
        service = DiscordService(token="dummy-token")
        raw_message = MagicMock(spec=discord.Message)
        raw_message.guild = MagicMock(id=111)
        raw_message.channel = MagicMock(id=333)
        raw_message.id = 444
        raw_message.author = MagicMock(spec=discord.Member, id=222, display_name="Other User")
        raw_message.content = "hello"
        raw_message.created_at = datetime(2026, 8, 1, 12, 34, 56, tzinfo=UTC)
        raw_message.reference = None
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock(return_value=raw_message)
        client.get_channel.return_value = channel

        # 試験実施
        result = await service.mention_user(111, 222, "hello")

        # 結果検証
        # 観点1、3
        channel.send.assert_called_once_with("<@222> hello", suppress_embeds=False)
        # 観点2
        assert result == DiscordIncomingMessage(
            guild_id=111,
            channel_id=333,
            message_id=444,
            author_id=222,
            author_name="Other User",
            is_owned=False,
            created_at="2026-08-01T21:34:56+09:00",
            content="hello",
        )

        # 試験実施
        channel.send.reset_mock()
        await service.mention_user(111, 222, "hello", suppress_embeds=True)

        # 結果検証
        # 観点4: suppress_embeds=True を指定すると、そのまま channel.send() に渡ること
        channel.send.assert_called_once_with("<@222> hello", suppress_embeds=True)

    async def test_mention_user_02(self, mocker: MockerFixture):
        """指定チャンネルを取得できない場合、チャンネル ID を含む ValueError を送出することを確認.

        観点1: get_channel() の戻り値が None の場合、チャンネル ID を含むメッセージの ValueError が
            送出されること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        service = DiscordService(token="dummy-token")
        client.get_channel.return_value = None

        # 試験実施、結果検証
        # 観点1
        with pytest.raises(ValueError, match="111"):
            await service.mention_user(111, 222, "hello")

    async def test_reply_message_01(self, mocker: MockerFixture):
        """reply_message() が指定メッセージへ reply() し、戻り値を返すことを確認.

        観点1: channel.fetch_message() で取得したメッセージの reply() が呼ばれること
        観点2: message.reply() の戻り値が DiscordIncomingMessage 化されて返ること
        観点3: suppress_embeds を省略した場合、False として message.reply() に渡ること
        観点4: suppress_embeds=True を指定すると、そのまま message.reply() に渡ること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        bot_user = MagicMock(spec=discord.ClientUser, id=999)
        client.user = bot_user
        service = DiscordService(token="dummy-token")
        message = MagicMock(spec=discord.Message)
        raw_message = MagicMock(spec=discord.Message)
        raw_message.guild = MagicMock(id=111)
        raw_message.channel = MagicMock(id=333)
        raw_message.id = 444
        raw_message.author = MagicMock(spec=discord.Member, id=222, display_name="Other User")
        raw_message.content = "hello"
        raw_message.created_at = datetime(2026, 8, 1, 12, 34, 56, tzinfo=UTC)
        raw_message.reference = None
        message.reply = AsyncMock(return_value=raw_message)
        channel = MagicMock(spec=discord.TextChannel)
        channel.fetch_message = AsyncMock(return_value=message)
        client.get_channel.return_value = channel

        # 試験実施
        result = await service.reply_message(111, 333, "hello")

        # 結果検証
        # 観点1、3
        channel.fetch_message.assert_called_once_with(333)
        message.reply.assert_called_once_with("hello", suppress_embeds=False)
        # 観点2: message.reply() の戻り値が DiscordIncomingMessage 化されて返ること
        assert result == DiscordIncomingMessage(
            guild_id=111,
            channel_id=333,
            message_id=444,
            author_id=222,
            author_name="Other User",
            is_owned=False,
            created_at="2026-08-01T21:34:56+09:00",
            content="hello",
        )

        # 試験実施
        message.reply.reset_mock()
        await service.reply_message(111, 333, "hello", suppress_embeds=True)

        # 結果検証
        # 観点4: suppress_embeds=True を指定すると、そのまま message.reply() に渡ること
        message.reply.assert_called_once_with("hello", suppress_embeds=True)

    async def test_reply_message_02(self, mocker: MockerFixture):
        """指定チャンネルを取得できない場合、チャンネル ID を含む ValueError を送出することを確認.

        観点1: get_channel() の戻り値が None の場合、チャンネル ID を含むメッセージの ValueError が
            送出されること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        service = DiscordService(token="dummy-token")
        client.get_channel.return_value = None

        # 試験実施、結果検証
        # 観点1
        with pytest.raises(ValueError, match="111"):
            await service.reply_message(111, 333, "hello")

    async def test_on_message_01(self, mocker: MockerFixture):
        """on_message() が自分自身の発言・DM を無視し、それ以外はハンドラへ変換して渡すことを確認.

        観点1: 他ユーザーによるサーバー内メッセージを受けると、登録済みハンドラへ
            DiscordIncomingMessage（各値が文字列化されたもの。author_name は表示名、
            is_owned は False、created_at は JST の ISO8601 文字列）が渡されること
        観点2: 自分自身（bot）の発言はハンドラが呼ばれないこと
        観点3: message.guild が None（DM）のメッセージはハンドラが呼ばれないこと
        観点4: ハンドラ未登録時に呼ばれても例外にならないこと
        観点5: ignore_own_messages=False で構築すると、自分自身（bot）の発言でも
            ハンドラ（is_owned=True）が呼ばれること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        bot_user = MagicMock(spec=discord.ClientUser, id=999)
        client.user = bot_user
        service = DiscordService(token="dummy-token")
        handler = MagicMock()
        service.set_message_handler(handler)

        other_message = MagicMock(spec=discord.Message)
        other_message.author = MagicMock(spec=discord.Member, id=222, display_name="Other User")
        other_message.guild = MagicMock(id=111)
        other_message.channel = MagicMock(id=333)
        other_message.id = 444
        other_message.content = "hello"
        other_message.created_at = datetime(2026, 8, 1, 12, 34, 56, tzinfo=UTC)
        other_message.reference = None

        # 試験実施
        await service.on_message(other_message)

        # 結果検証
        # 観点1
        handler.assert_called_once_with(
            DiscordIncomingMessage(
                guild_id=111,
                channel_id=333,
                message_id=444,
                author_id=222,
                author_name="Other User",
                is_owned=False,
                created_at="2026-08-01T21:34:56+09:00",
                content="hello",
            )
        )

        # 試験準備
        handler.reset_mock()
        own_message = MagicMock(spec=discord.Message)
        own_message.author = bot_user
        own_message.guild = MagicMock(id=111)
        own_message.reference = None

        # 試験実施
        await service.on_message(own_message)

        # 結果検証
        # 観点2: 自分自身（bot）の発言はハンドラが呼ばれないこと
        handler.assert_not_called()

        # 試験準備
        dm_message = MagicMock(spec=discord.Message)
        dm_message.author = MagicMock(spec=discord.User, id=555)
        dm_message.guild = None

        # 試験実施
        await service.on_message(dm_message)

        # 結果検証
        # 観点3: message.guild が None（DM）のメッセージはハンドラが呼ばれないこと
        handler.assert_not_called()

        # 試験準備
        service_no_handler = DiscordService(token="dummy-token")

        # 試験実施、結果検証
        # 観点4: ハンドラ未登録時に呼ばれても例外にならないこと
        await service_no_handler.on_message(other_message)

        # 試験準備
        service_allow_own = DiscordService(token="dummy-token", ignore_own_messages=False)
        service_allow_own.set_message_handler(handler)
        handler.reset_mock()

        # 試験実施
        await service_allow_own.on_message(own_message)

        # 結果検証
        # 観点5: ignore_own_messages=False なら、bot 自身の発言でもハンドラが呼ばれること
        handler.assert_called_once()
        invocation: DiscordIncomingMessage = handler.call_args[0][0]
        assert invocation.is_owned is True

    async def test_on_message_02(self, mocker: MockerFixture):
        """on_message() が返信の投稿の返信先 message_id をハンドラへ渡すことを確認.

        観点1: 返信の投稿は、ハンドラへ渡される reply_to_message_id に返信先の message_id が入ること
        観点2: 返信でない投稿（reference が None）は reply_to_message_id が None であること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        client.user = MagicMock(spec=discord.ClientUser, id=999)
        service = DiscordService(token="dummy-token")
        handler = MagicMock()
        service.set_message_handler(handler)
        message = MagicMock(spec=discord.Message)
        message.author = MagicMock(spec=discord.Member, id=222, display_name="Other User")
        message.guild = MagicMock(id=111)
        message.channel = MagicMock(id=333)
        message.id = 444
        message.content = "hello"
        message.created_at = datetime(2026, 8, 1, 12, 34, 56, tzinfo=UTC)
        message.reference = MagicMock(spec=discord.MessageReference, message_id=555)

        # 試験実施
        await service.on_message(message)
        message.reference = None
        await service.on_message(message)

        # 結果検証
        replied, not_replied = (call.args[0] for call in handler.call_args_list)
        # 観点1
        assert replied.reply_to_message_id == 555
        # 観点2
        assert not_replied.reply_to_message_id is None

    def test_guild_ids_01(self, mocker: MockerFixture):
        """guild_ids が参加中サーバー ID のリストとして返すことを確認.

        観点1: client.guilds の各 id がそのままリストとして返ること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        service = DiscordService(token="dummy-token")
        client.guilds = [MagicMock(id=111), MagicMock(id=222)]

        # 試験実施、結果検証
        # 観点1
        assert service.guild_ids == [111, 222]

    async def test_start_stop_01(self, mocker: MockerFixture):
        """start()/stop() が接続開始・終了を制御することを確認.

        観点1: start() が client.start() を非同期タスクとして起動すること
        観点2: stop() がそのタスクをキャンセルし、クライアントの終了処理が実行されること
        """

        # 試験準備
        async def _forever(*_: object) -> None:
            await asyncio.sleep(3600)

        client = mocker.patch("discord.Client").return_value
        client.is_closed.return_value = False
        service = DiscordService(token="dummy-token")
        client.start = AsyncMock(side_effect=_forever)

        # 試験実施
        service.start()
        await asyncio.sleep(0.01)

        # 結果検証
        # 観点1
        client.start.assert_called_once_with("dummy-token")
        assert service._task is not None
        task = service._task

        # 試験実施
        await service.stop()

        # 結果検証
        # 観点2: stop() がそのタスクをキャンセルし、クライアントの終了処理が実行されること
        assert task.cancelled()
        client.__aexit__.assert_awaited_once()

    async def test_start_03(self, mocker: MockerFixture, caplog: pytest.LogCaptureFixture):
        """Discord のログイン失敗がログに記録されることを確認.

        観点1: 接続タスクで LoginFailure が発生すると、接続失敗と原因をログに残す
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        client.is_closed.return_value = False
        client.start = AsyncMock(side_effect=discord.LoginFailure("ログイン失敗"))
        service = DiscordService(token="dummy-token")

        # 試験実施
        service.start()
        await asyncio.sleep(0)

        # 結果検証
        # 観点1
        assert "Discord への接続に失敗しました。" in caplog.text
        assert "LoginFailure: ログイン失敗" in caplog.text

    async def test_run_on_event_loop_01(self, mocker: MockerFixture):
        """同期呼び出し元が Discord のイベントループで処理結果を受け取れること."""
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        client.is_closed.return_value = False
        service = DiscordService(token="dummy-token")
        loop = asyncio.get_running_loop()

        async def operation(channel_id: int) -> int:
            assert asyncio.get_running_loop() is loop
            return channel_id

        # 試験実施
        service.start()
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(service.run_on_event_loop, operation, 42), timeout=2
            )
            with pytest.raises(RuntimeError, match="別スレッド"):
                service.run_on_event_loop(operation, 42)
        finally:
            await service.stop()

        # 結果検証
        assert result == 42

    def test_list_channels_01(self, mocker: MockerFixture):
        """list_channels() がテキストチャンネルのみを対象に一覧を返すことを確認.

        観点1: client.get_all_channels() の戻り値のうち discord.TextChannel のみが
            結果に含まれること
        """
        # 試験準備
        client = mocker.patch("discord.Client").return_value
        service = DiscordService(token="dummy-token")
        text_channel = MagicMock(spec=discord.TextChannel)
        text_channel.id = 111
        text_channel.guild = MagicMock(id=999)
        voice_channel = MagicMock(spec=discord.VoiceChannel)
        client.get_all_channels.return_value = [text_channel, voice_channel]

        # 試験実施
        result = service.list_channels()

        # 結果検証
        # 観点1
        assert result == [{"guild_id": 999, "channel_id": 111}]


class TestDiscordIncomingMessage:
    def test_str_01(self):
        """__str__() が 1 行のヘッダと本文からなる文字列を返すことを確認.

        観点1: 1 行目のヘッダに message_id、投稿日時、投稿者名、<@投稿者 ID> が含まれ、
            2 行目以降が本文であること
        観点2: is_owned が真の場合のみヘッダに (自分) が付くこと
        観点3: reply_to_message_id がある場合のみヘッダに ↩ と返信先 ID が付くこと
        """
        # 試験準備
        message = DiscordIncomingMessage(
            guild_id=111,
            channel_id=222,
            message_id=333,
            author_id=444,
            author_name="Some User",
            is_owned=False,
            created_at="2026-08-01T21:34:56+09:00",
            content="hello\nworld",
        )

        # 試験実施
        header, *body = str(message).split("\n")

        # 結果検証
        # 観点1
        assert header == "[333] 2026-08-01T21:34:56+09:00 Some User <@444>"
        assert body == ["hello", "world"]

        # 試験実施
        owned_header = str(replace(message, is_owned=True)).split("\n")[0]
        replied_header = str(replace(message, reply_to_message_id=555)).split("\n")[0]

        # 結果検証
        # 観点2
        assert owned_header == f"{header} (自分)"
        assert "(自分)" not in header
        # 観点3
        assert replied_header == f"{header} ↩555"
        assert "↩" not in header


class TestDiscordChannel:
    def test_init_01(self):
        """__init__() が service.set_message_handler() へ自身の on_message を登録することを確認.

        観点1: service.set_message_handler() が channel.on_message で呼ばれること
        """
        # 試験準備
        service = MagicMock(spec=DiscordService)

        # 試験実施
        channel = DiscordChannel(service=service)

        # 結果検証
        # 観点1
        service.set_message_handler.assert_called_once_with(channel._on_message)

    def test_on_received_01(self):
        """受信したメッセージを AgentInvocation に変換し、receiver の on_received() へ渡すこと.

        観点1: content を持つ AgentInvocation が emit されること
        観点2: emit される AgentInvocation が期待通りであること
            content: チャネルの情報（channel、final_response、description、channel_id、guild_id）と
                本文が含まれること
            context["request_id"]: 空でない文字列であること
        """
        # 試験準備
        service = MagicMock(spec=DiscordService)
        channel = DiscordChannel(service=service)
        received = MagicMock(spec=Receiver)
        channel.receiver = received
        message = DiscordIncomingMessage(
            guild_id=111,
            channel_id=222,
            message_id=333,
            author_id=444,
            author_name="Some User",
            is_owned=False,
            created_at="2026-08-01T21:34:56+09:00",
            content="hello",
        )

        # 試験実施
        channel._on_message(message)

        # 結果検証
        # 観点1
        received.on_received.assert_called_once()
        # 観点2
        invocation: AgentInvocation = received.on_received.call_args[0][0]
        content = invocation["input"]["messages"][-1].content
        assert "channel: discord" in content
        assert "final_response: RESPONSE_ACTIVITY_LOG" in content
        assert f"description: {DISCORD_CHANNEL_DESCRIPTION}" in content
        assert "guild_id: 111" in content
        assert "channel_id: 222" in content
        assert "hello" in content
        assert isinstance(invocation["context"]["request_id"], str)  # pyright: ignore[reportTypedDictNotRequiredAccess]
        assert invocation["context"]["request_id"] != ""  # pyright: ignore[reportTypedDictNotRequiredAccess]


def test_build_01(mocker: MockerFixture, caplog: pytest.LogCaptureFixture):
    """agent_id ごとの環境変数のトークンで、agent_id をキーとする DiscordService の辞書を作ること.

    観点1: agent_id を大文字にした名前の環境変数のトークンで DiscordService が生成されること
    観点2: 環境変数が未設定の場合、AA_DISCORD_BOT_TOKEN が設定されていても、その agent_id が
        辞書に含まれず、警告ログが出ること
    """
    # 試験準備
    config = Config(mode="MULTI", agents={"rune": {}, "holo2": {}})
    m_service = mocker.patch("assistant_agent.services.discord.DiscordService")
    mocker.patch.dict(
        os.environ, {"AA_DISCORD_TOKEN_RUNE": "token-rune", "AA_DISCORD_TOKEN_HOLO2": "token-holo2"}
    )

    # 試験実施
    result_set = build(config)
    del os.environ["AA_DISCORD_TOKEN_RUNE"]
    del os.environ["AA_DISCORD_TOKEN_HOLO2"]
    os.environ["AA_DISCORD_BOT_TOKEN"] = "token-bot"
    result_unset = build(config)

    # 結果検証
    # 観点1: agent_id を大文字にした名前の環境変数のトークンで DiscordService が生成されること
    assert m_service.call_args_list[:2] == [call(token="token-rune"), call(token="token-holo2")]
    assert result_set == {"rune": m_service.return_value, "holo2": m_service.return_value}
    # 観点2: 環境変数が未設定の場合、その agent_id が辞書に含まれず、警告ログが出ること
    assert m_service.call_count == 2
    assert result_unset == {}
    assert "AA_DISCORD_TOKEN_RUNE" in caplog.text
    assert "AA_DISCORD_TOKEN_HOLO2" in caplog.text
