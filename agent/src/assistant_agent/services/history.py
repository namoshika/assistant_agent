import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from assistant_agent.entities.postgres import HistoryEntity
from assistant_agent.store import PostgresStoreConnector
from assistant_agent.utils.absclass import HistoryRecord, HistoryStore
from assistant_agent.utils.context import ContextRegistry


class HistoryService(HistoryStore):
    """エージェントごとの会話履歴を DB に保存する."""

    def __init__(self, history_entity: type, sa_engine: AsyncEngine) -> None:
        """履歴の保存先となるテーブルとエンジンを保持する."""
        self._entity = history_entity
        self._engine = sa_engine

    async def setup(self) -> None:
        """会話履歴テーブルを作成する."""
        async with self._engine.begin() as conn:
            await conn.run_sync(self._entity.metadata.create_all)

    async def load(self, agent_id: str) -> tuple[BaseMessage | None, list[HistoryRecord]]:
        """最新の要約と、その対象範囲より後のメッセージを返す."""
        entity = self._entity
        agent_rows = select(entity).where(entity.agent_id == agent_id)
        message_rows = agent_rows.where(entity.kind == "message").order_by(entity.history_id)

        async with AsyncSession(self._engine) as session:
            summary_row = await session.scalar(
                agent_rows.where(entity.kind == "summary")
                .order_by(entity.history_id.desc())
                .limit(1)
            )
            if summary_row is not None:
                message_rows = message_rows.where(entity.history_id > summary_row.covered_until)
            rows = list(await session.scalars(message_rows))

        summary = None
        if summary_row is not None:
            summary = messages_from_dict([summary_row.message])[0]
        messages = messages_from_dict([row.message for row in rows])
        records = [
            HistoryRecord(row.history_id, message)
            for row, message in zip(rows, messages, strict=True)
        ]
        return summary, records

    async def append(self, agent_id: str, messages: Sequence[BaseMessage]) -> list[HistoryRecord]:
        """今回の入力と生成メッセージをまとめて追記し、保存した行を返す."""
        records = [HistoryRecord(str(uuid.uuid7()), message) for message in messages]
        async with AsyncSession(self._engine) as session:
            session.add_all(
                self._entity(
                    history_id=record.history_id, agent_id=agent_id, kind="message", message=data
                )
                for record, data in zip(records, messages_to_dict(messages), strict=True)
            )
            await session.commit()

        return records

    async def add_summary(self, agent_id: str, summary: BaseMessage, covered_until: str) -> None:
        """対象範囲を記録した要約を追記する."""
        async with AsyncSession(self._engine) as session:
            session.add(
                self._entity(
                    history_id=str(uuid.uuid7()),
                    agent_id=agent_id,
                    kind="summary",
                    message=messages_to_dict([summary])[0],
                    covered_until=covered_until,
                )
            )

            await session.commit()


@ContextRegistry.register("history_service")
def build(store_conn: PostgresStoreConnector, **_: Any) -> HistoryService:
    """PostgresStoreConnector から履歴サービスを組み立てる."""
    return HistoryService(history_entity=HistoryEntity, sa_engine=store_conn.get_engine())
