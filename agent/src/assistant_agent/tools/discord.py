import logging
from typing import TypedDict

from langchain.tools import ToolRuntime, tool
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

from assistant_agent.services.discord import (
    DISCORD_MESSAGES_TMPL,
    DiscordIncomingMessage,
    DiscordService,
)


class DiscordContext(TypedDict):
    agent_id: str
    discord_services: dict[str, DiscordService]


class GetMessagesInput(BaseModel):
    channel_id: str = Field(description="取得対象チャンネルの Discord チャンネル ID")
    limit: int = Field(
        default=10, description="会話履歴に無い文脈を補うために取得する直近メッセージの最大件数"
    )


@tool(args_schema=GetMessagesInput, response_format="content_and_artifact")
def discord_get_messages(
    channel_id: str,
    limit: int,
    runtime: ToolRuntime[DiscordContext],
) -> tuple[str, list[DiscordIncomingMessage] | None]:
    """指定チャンネルの直近メッセージ一覧を取得する.

    会話履歴に無い文脈を補う場合にのみ使う。履歴にある投稿の再取得には使わない。

    各メッセージは 1 行のヘッダと本文からなる。
    ヘッダは `[message_id] 投稿日時(JST) 投稿者名 <@投稿者の Discord ユーザー ID>` の形式で、
    次の印が付くことがある。
    - (自分): 自分（Bot 自身）の投稿
    - ↩message_id: 返信の場合の返信先の message_id
    """
    service = _get_service(runtime)
    try:
        messages = service.run_on_event_loop(service.get_messages, int(channel_id), limit)
        content = PromptTemplate.from_template(DISCORD_MESSAGES_TMPL).format(
            channel_id=channel_id,
            messages="\n".join(str(m) for m in messages),
        )
        return content, messages
    except Exception as ex:
        logger = logging.getLogger(__name__)
        logger.exception("Failed to get Discord messages")
        return f"{type(ex).__name__}: {ex}", None


@tool
def discord_send_message(
    channel_id: str,
    content: str,
    runtime: ToolRuntime[DiscordContext],
    suppress_embeds: bool = Field(
        default=False, description="URL のリンクプレビュー（embed）を非表示にするか"
    ),
) -> str:
    """指定チャンネルへメッセージを投稿する. ※この関数を呼び出さない限り、テキスト出力はユーザーに届かない."""  # noqa: E501
    service = _get_service(runtime)
    try:
        service.run_on_event_loop(
            service.send_message, int(channel_id), content, suppress_embeds=suppress_embeds
        )
        return "Message sent successfully."
    except Exception as ex:
        logger = logging.getLogger(__name__)
        logger.exception("Failed to send Discord message")
        return f"{type(ex).__name__}: {ex}"


@tool
def discord_mention_user(
    channel_id: str,
    user_id: str,
    content: str,
    runtime: ToolRuntime[DiscordContext],
    suppress_embeds: bool = Field(
        default=False, description="URL のリンクプレビュー（embed）を非表示にするか"
    ),
) -> str:
    """指定チャンネルでユーザーへメンション付き投稿をする.

    メンションは本関数が自動で付与するため、content にメンション（例: <@user_id>）を含めないこと。
    含めるとメンションが重複する。
    """
    service = _get_service(runtime)
    try:
        service.run_on_event_loop(
            service.mention_user,
            int(channel_id),
            int(user_id),
            content,
            suppress_embeds=suppress_embeds,
        )
        return "Message sent successfully."
    except Exception as ex:
        logger = logging.getLogger(__name__)
        logger.exception("Failed to mention Discord user")
        return f"{type(ex).__name__}: {ex}"


@tool
def discord_reply_message(
    channel_id: str,
    message_id: str,
    content: str,
    runtime: ToolRuntime[DiscordContext],
    suppress_embeds: bool = Field(
        default=False, description="URL のリンクプレビュー（embed）を非表示にするか"
    ),
) -> str:
    """指定メッセージへ返信する."""
    service = _get_service(runtime)
    try:
        service.run_on_event_loop(
            service.reply_message,
            int(channel_id),
            int(message_id),
            content,
            suppress_embeds=suppress_embeds,
        )
        return "Message sent successfully."
    except Exception as ex:
        logger = logging.getLogger(__name__)
        logger.exception("Failed to reply to Discord message")
        return f"{type(ex).__name__}: {ex}"


def _get_service(runtime: ToolRuntime[DiscordContext]) -> DiscordService:
    """実行中のエージェントの agent_id に対応する DiscordService を返す."""
    return runtime.context["discord_services"][runtime.context["agent_id"]]
