import asyncio
import os
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path

import pytest
from langchain_core.messages import BaseMessage
from mlflow.tracing import disable

from assistant_agent.utils.absclass import AgentInvocation, Receiver
from assistant_agent.utils.workflow import StatefulAgent


@pytest.fixture(scope="session", autouse=True)
def profile_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """AA_PROFILE_DIR をテスト用一時ディレクトリへ差し替える.

    本番・デバッグ実行用のプロファイルディレクトリを汚さないようにする。
    """
    profile_dir = tmp_path_factory.mktemp("assistant_agent_profile")
    os.environ["AA_PROFILE_DIR"] = str(profile_dir)
    yield profile_dir
    del os.environ["AA_PROFILE_DIR"]


@pytest.fixture(scope="session", autouse=True)
def disable_tracing() -> None:
    """テスト全体で mlflow のトレースを無効にする.

    トレースは、アプリを通常に起動したときだけ記録する。無効にしないと、@mlflow.trace が付いた
    コードを呼ぶテストが、実サーバー（.env の追跡先）へトレースを送る。
    """
    disable()


@pytest.fixture()
def receive_reply() -> Callable[[StatefulAgent, BaseMessage, float], Awaitable[BaseMessage]]:
    """StatefulAgent を起動して入力を1件送り、配信された最終応答を返す関数を返す.

    関数は応答を受け取った後に StatefulAgent を停止する。引数は StatefulAgent、入力、
    応答を待つ秒数の順とする。
    """

    async def receive(agent: StatefulAgent, message: BaseMessage, timeout: float) -> BaseMessage:
        replies = _ReplyQueue()
        agent.receiver = replies
        agent.start()
        try:
            agent.on_received(AgentInvocation(input={"messages": [message]}, context={}))
            reply = await asyncio.wait_for(replies.queue.get(), timeout=timeout)
        finally:
            agent.stop()
            await agent.wait_until_stopped()
        return reply["input"]["messages"][-1]

    return receive


class _ReplyQueue(Receiver):
    """配信された応答を受け取るキュー."""

    def __init__(self) -> None:
        """空のキューを作る."""
        self.queue: asyncio.Queue[AgentInvocation] = asyncio.Queue()

    def on_received(self, invocation: AgentInvocation) -> None:
        """配信された応答をキューに積む."""
        self.queue.put_nowait(invocation)
