import asyncio
from typing import Any, cast

import pytest
from langchain_core.messages import HumanMessage

from assistant_agent import agents
from assistant_agent.services.history import HistoryService
from assistant_agent.store import PostgresStoreConnector
from assistant_agent.utils.absclass import ActiveEmitter, AgentInvocation, Receiver
from assistant_agent.utils.context import CommonContext
from assistant_agent.utils.workflow import BroadcastPipe

_REPLY_TIMEOUT_SECONDS = 30


class _DummyActiveEmitter(ActiveEmitter):
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class _DummyReceiver(Receiver):
    def __init__(self, event: asyncio.Event):
        self.received: list[Any] = []
        self._event = event

    def on_received(self, invocation: AgentInvocation) -> None:
        self.received.append(invocation)
        self._event.set()


@pytest.mark.integration
@pytest.mark.parametrize("module_name", ["sample", "holo", "rune"])
async def test_receive_01(
    module_name: str, pg_entity_history: type, pg_conn: PostgresStoreConnector
) -> None:
    """各エージェントが実 LLM で入力を処理し、応答を配信できることを確認.

    観点1: BroadcastPipe で接続した発信元から新着を流すこと
    観点2: 各エージェントの応答が購読者へ配信されること
    """
    # 試験準備
    history = HistoryService(pg_entity_history, pg_conn.get_engine())
    context = cast(CommonContext, {"history_service": history})
    stateful_agent = agents.get_agent(module_name, module_name, context)

    source = _DummyActiveEmitter()
    BroadcastPipe(source, [stateful_agent])
    received_event = asyncio.Event()
    received = _DummyReceiver(received_event)
    stateful_agent.receiver = received

    try:
        # 試験実施
        invocation = AgentInvocation(
            input={"messages": [HumanMessage("こんにちは。自己紹介してください。")]},
            context={},
        )
        stateful_agent.start()
        source.emit(invocation)
        await asyncio.wait_for(received_event.wait(), timeout=_REPLY_TIMEOUT_SECONDS)

        # 結果検証
        # 観点1
        assert len(received.received) == 1
        # 観点2: 各エージェントの応答が購読者へ配信されること
        assert received.received[0]["input"]["messages"][-1].content
    finally:
        stateful_agent.stop()
        await stateful_agent.wait_until_stopped()
