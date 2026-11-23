import asyncio
import logging
import os
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

import discord
import mlflow
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate

from assistant_agent.config import Config
from assistant_agent.utils.absclass import AgentInvocation, Emitter
from assistant_agent.utils.context import ContextRegistry
from assistant_agent.utils.format import format_channel_input

DISCORD_CHANNEL_DESCRIPTION = "相手からの新しい発話を受信しました。"

DISCORD_MESSAGES_TMPL = """\
# Discord Messages (channel_id: {channel_id})
{messages}
"""


DISCORD_MESSAGE_TMPL = """\
[{{ message.message_id }}] {{ message.created_at }} {{ message.author_name }} \
<@{{ message.author_id }}>\
{% if message.is_owned %} (自分){% endif %}\
{% if message.reply_to_message_id is not none %} ↩{{ message.reply_to_message_id }}{% endif %}
{{ message.content }}"""


@dataclass(frozen=True)
class DiscordIncomingMessage:
    """DiscordService が受信した新着メッセージ（discord.py の型に依存しない受け渡し用）."""

    guild_id: int
    channel_id: int
    message_id: int
    author_id: int
    author_name: str
    created_at: str
    is_owned: bool
    content: str
    reply_to_message_id: int | None = None

    def __str__(self) -> str:
        """1 行のヘッダ（投稿の識別情報と、自分の投稿・返信先の印）と本文の文字列にする."""
        return PromptTemplate.from_template(DISCORD_MESSAGE_TMPL, template_format="jinja2").format(
            message=self
        )


class DiscordService:
    """discord.py の Bot クライアントに対する実処理（送信・取得・接続制御）をまとめたクラス."""

    def __init__(self, token: str, *, ignore_own_messages: bool = True):
        """token（Bot トークン）を保持し discord.Client を構成する.

        ignore_own_messages は on_message() が Bot 自身の発言を無視するかどうかを制御する
        （デフォルト True。結合テストが自分自身の投稿で受信を検証する用途にのみ False を渡す）。
        """
        self._token = token
        self._ignore_own_messages = ignore_own_messages
        intents = discord.Intents.default()
        intents.message_content = True
        self._client = discord.Client(intents=intents)
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._message_handler: Callable[[DiscordIncomingMessage], None] | None = None
        self._client.event(self.on_message)

    def set_message_handler(self, handler: Callable[[DiscordIncomingMessage], None]) -> None:
        """新着メッセージの受け取り先を登録する（登録は1つのみ。再登録は上書き）."""
        self._message_handler = handler

    async def on_message(self, message: discord.Message) -> None:
        """discord.py のイベントディスパッチから呼ばれる（メソッド名は on_message で固定）."""
        if self._message_handler is None:
            return
        if self._ignore_own_messages and message.author == self._client.user:
            return
        if message.guild is None:
            return
        self._message_handler(self._to_incoming_message(message))

    @property
    def guild_ids(self) -> list[int]:
        """参加中サーバー ID の一覧を取得する."""
        return [guild.id for guild in self._client.guilds]

    async def wait_until_ready(self) -> None:
        """discord.py の接続完了を待つ（結合テストが起動直後の疎通待ちに使う）."""
        await self._client.wait_until_ready()

    def start(self) -> None:
        """接続を開始する（起動済みなら何もしない）."""
        if self._task is not None and not self._task.done():
            return
        if self._client.is_closed():
            self._client.clear()

        async def _connect(token: str) -> None:
            try:
                async with self._client:
                    await self._client.start(token)
            except Exception:
                logging.getLogger(__name__).exception("Discord への接続に失敗しました。")

        self._loop = asyncio.get_running_loop()
        self._task = self._loop.create_task(_connect(self._token))

    async def stop(self) -> None:
        """接続を停止し、Discord クライアントの終了処理を待つ."""
        task = self._task
        if task is None:
            return
        if not task.cancelling() and not self._client.is_closed():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self._loop = None

    def run_on_event_loop[T, **P](
        self,
        operation: Callable[P, Coroutine[Any, Any, T]],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        """同期ツールから Discord の処理を依頼し、結果が返るまで待つ."""
        loop = self._loop
        if loop is None or not loop.is_running():
            raise RuntimeError("Discord のイベントループが起動していません。")
        try:
            caller_loop = asyncio.get_running_loop()
        except RuntimeError:
            caller_loop = None
        if caller_loop is loop:
            raise RuntimeError("Discord ツールはイベントループとは別スレッドで実行してください。")
        coroutine = operation(*args, **kwargs)
        try:
            result = asyncio.run_coroutine_threadsafe(coroutine, loop)
        except RuntimeError:
            coroutine.close()
            raise
        return result.result()

    @mlflow.trace(span_type="RETRIEVER")
    async def get_messages(self, channel_id: int, limit: int = 20) -> list[DiscordIncomingMessage]:
        """指定チャンネルの直近メッセージ一覧を取得する."""
        channel = self._get_text_channel(channel_id)
        return [self._to_incoming_message(msg) async for msg in channel.history(limit=limit)]

    @mlflow.trace(span_type="TOOL")
    async def send_message(
        self, channel_id: int, content: str, *, suppress_embeds: bool = False
    ) -> DiscordIncomingMessage:
        """指定チャンネルへメンションなしでメッセージを投稿する."""
        channel = self._get_text_channel(channel_id)
        return self._to_incoming_message(
            await channel.send(content, suppress_embeds=suppress_embeds)
        )

    @mlflow.trace(span_type="TOOL")
    async def reply_message(
        self, channel_id: int, message_id: int, content: str, *, suppress_embeds: bool = False
    ) -> DiscordIncomingMessage:
        """指定メッセージへ返信する."""
        channel = self._get_text_channel(channel_id)
        message = await channel.fetch_message(message_id)
        return self._to_incoming_message(
            await message.reply(content, suppress_embeds=suppress_embeds)
        )

    @mlflow.trace(span_type="TOOL")
    async def mention_user(
        self, channel_id: int, user_id: int, content: str, *, suppress_embeds: bool = False
    ) -> DiscordIncomingMessage:
        """指定チャンネルへユーザーへのメンション付きメッセージを投稿する."""
        channel = self._get_text_channel(channel_id)
        return self._to_incoming_message(
            await channel.send(f"<@{user_id}> {content}", suppress_embeds=suppress_embeds)
        )

    def list_channels(self) -> list[dict[str, int]]:
        """参加中のテキストチャンネル一覧（サーバー ID・チャンネル ID）を取得する."""
        return [
            {"guild_id": ch.guild.id, "channel_id": ch.id}
            for ch in self._client.get_all_channels()
            if isinstance(ch, discord.TextChannel)
        ]

    def _get_text_channel(self, channel_id: int) -> discord.TextChannel:
        """指定 ID のテキストチャンネルを返す.

        Raises:
            ValueError: チャンネルが存在しない、またはこの bot から見えない場合。
            TypeError: チャンネルがテキストチャンネルではない場合。
        """
        channel = self._client.get_channel(channel_id)
        if channel is None:
            raise ValueError(
                f"Discord のチャンネルが見つかりません。存在しないか、この bot から見えません "
                f"(channel_id: {channel_id})"
            )
        if not isinstance(channel, discord.TextChannel):
            raise TypeError(
                f"Discord のチャンネルがテキストチャンネルではありません "
                f"(channel_id: {channel_id}, 種類: {type(channel).__name__})"
            )
        return channel

    def _to_incoming_message(self, message: discord.Message) -> DiscordIncomingMessage:
        """discord.Message を discord.py 非依存の DiscordIncomingMessage へ変換する."""
        assert message.guild is not None
        is_owned = self._client.user is not None and message.author.id == self._client.user.id
        return DiscordIncomingMessage(
            guild_id=message.guild.id,
            channel_id=message.channel.id,
            message_id=message.id,
            author_id=message.author.id,
            author_name=message.author.display_name,
            created_at=message.created_at.astimezone(ZoneInfo("Asia/Tokyo")).isoformat(),
            content=message.content,
            is_owned=is_owned,
            reply_to_message_id=message.reference.message_id if message.reference else None,
        )


@ContextRegistry.register("discord_services")
def build(config: Config, **_: Any) -> dict[str, DiscordService]:
    """agent_id ごとの bot トークンで DiscordService を生成し、agent_id をキーとする辞書を返す.

    トークンは環境変数 `AA_DISCORD_TOKEN_{AGENT_ID}`（agent_id を大文字にした名前）から取得する。
    未設定の場合は、他の環境変数へフォールバックせず、その agent_id を辞書に入れない
    （そのエージェントは Discord なしで起動する）。
    """
    logger = logging.getLogger(__name__)
    services: dict[str, DiscordService] = {}
    for agent_id in config.agents:
        name = f"AA_DISCORD_TOKEN_{agent_id.upper()}"
        token = os.getenv(name)
        if token is None:
            logger.warning(
                f"環境変数 {name} が未設定のため、agent_id {agent_id} は Discord なしで起動します。"
            )
            continue
        services[agent_id] = DiscordService(token=token)
    return services


class DiscordChannel(Emitter):
    """DiscordService の発信を Emitter として配線するクラス（discord.py 非依存）."""

    def __init__(self, service: DiscordService):
        """service（DiscordService）を受け取り、新着メッセージのハンドラを登録する."""
        super().__init__()
        service.set_message_handler(self._on_message)

    def _on_message(self, message: DiscordIncomingMessage) -> None:
        """DiscordService から渡された新着メッセージを AgentInvocation にして emit する."""
        content = format_channel_input(
            channel="discord",
            description=DISCORD_CHANNEL_DESCRIPTION,
            fields={"channel_id": message.channel_id, "guild_id": message.guild_id},
            content=str(message),
        )
        self.emit(
            AgentInvocation(
                input={"messages": [HumanMessage(content=content)]},
                context={"request_id": str(uuid.uuid7())},
            )
        )
