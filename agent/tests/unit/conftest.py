import uuid
from collections.abc import Sequence

import pytest
from langchain_core.messages import BaseMessage

from assistant_agent.utils.absclass import HistoryRecord, HistoryStore


class InMemoryHistoryStore(HistoryStore):
    """単体テストで履歴と要約を保持する."""

    def __init__(self) -> None:
        """会話履歴を空で初期化する."""
        self._records: dict[str, list[HistoryRecord]] = {}
        self._summaries: dict[str, tuple[BaseMessage, str]] = {}

    async def load(self, agent_id: str) -> tuple[BaseMessage | None, list[HistoryRecord]]:
        """最新の要約と、要約範囲より後のメッセージを返す."""
        records = self._records.get(agent_id, [])
        if agent_id not in self._summaries:
            return None, list(records)

        summary, covered_until = self._summaries[agent_id]
        return summary, [row for row in records if row.history_id > covered_until]

    async def append(self, agent_id: str, messages: Sequence[BaseMessage]) -> list[HistoryRecord]:
        """メッセージを順に追記し、保存した行を返す."""
        appended = [HistoryRecord(str(uuid.uuid7()), message) for message in messages]
        self._records.setdefault(agent_id, []).extend(appended)
        return appended

    async def add_summary(self, agent_id: str, summary: BaseMessage, covered_until: str) -> None:
        """指定された行までを対象とする要約を保存する."""
        self._summaries[agent_id] = (summary, covered_until)


@pytest.fixture()
def history_store() -> HistoryStore:
    """テストごとに空の履歴を返す."""
    return InMemoryHistoryStore()
