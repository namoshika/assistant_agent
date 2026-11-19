from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class FakeChatModel(GenericFakeChatModel):
    """bind_tools() を受け付け、渡された応答を順に返す偽のチャットモデル."""

    def bind_tools(self, tools: Any, **_: Any) -> FakeChatModel:
        """ツールを受け取り、自身を返す."""
        return self


def fake_chat_model(*replies: AIMessage | str) -> FakeChatModel:
    """渡された応答を順に返す偽のチャットモデルを返す."""
    return FakeChatModel(messages=iter(replies))
