import abc
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Required, TypedDict

from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage
from langchain_core.vectorstores import VectorStore
from sqlalchemy.ext.asyncio import AsyncEngine

from assistant_agent.utils.context import InvocationContext


class StoreConnector(abc.ABC):
    """検索・取り込み用の非同期エンジンとベクトルストアを提供する."""

    @abc.abstractmethod
    def get_engine(self) -> AsyncEngine:
        """非同期 SQLAlchemy エンジンを返す."""
        raise NotImplementedError

    @abc.abstractmethod
    async def get_vector_store(self, entity: type, embedding: Embeddings) -> VectorStore:
        """指定したテーブルを使うベクトルストアを返す."""
        raise NotImplementedError


class HistoryStore(abc.ABC):
    """エージェントごとの会話履歴を永続化する."""

    @abc.abstractmethod
    async def load(self, agent_id: str) -> tuple[BaseMessage | None, list[HistoryRecord]]:
        """最新の要約と、要約範囲より後のメッセージを返す.

        Returns:
            最新の要約（無い場合は None）と、要約範囲より後のメッセージ（時系列順）。
        """
        raise NotImplementedError

    @abc.abstractmethod
    async def append(self, agent_id: str, messages: Sequence[BaseMessage]) -> list[HistoryRecord]:
        """メッセージを順に追記し、保存した行を追記した順に返す."""
        raise NotImplementedError

    @abc.abstractmethod
    async def add_summary(self, agent_id: str, summary: BaseMessage, covered_until: str) -> None:
        """指定された行までを対象とする要約を保存する."""
        raise NotImplementedError


@dataclass(frozen=True)
class HistoryRecord:
    """保存行の識別子と復元した会話メッセージ."""

    history_id: str
    message: BaseMessage


class Receiver(abc.ABC):
    """メッセージを受信できる抽象クラス."""

    @abc.abstractmethod
    def on_received(self, invocation: AgentInvocation) -> None:
        """外部から AgentInvocation を1件受け取る."""
        raise NotImplementedError


class Emitter(abc.ABC):
    """メッセージを発信できる抽象クラス（配信先の Receiver を1つ登録し、配信できる）."""

    def __init__(self):
        """配信先を未登録状態で初期化する."""
        self.receiver: Receiver | None = None

    def emit(self, invocation: AgentInvocation) -> None:
        """登録済みの配信先へ同期的に配信する（派生クラスはこれを使って送信する）."""
        if self.receiver is not None:
            self.receiver.on_received(invocation)


class ActiveEmitter(Emitter):
    """能動的に動作できる Emitter（起動・停止を持つ）."""

    @abc.abstractmethod
    def start(self) -> None:
        """動作を開始する."""
        raise NotImplementedError

    @abc.abstractmethod
    def stop(self) -> None:
        """動作を終了する."""
        raise NotImplementedError


class AgentInvocation(TypedDict, total=False):
    """パイプラインを流れる入力・応答（input、context）の集合."""

    input: Required[dict[str, Any]]
    context: Required[InvocationContext]
