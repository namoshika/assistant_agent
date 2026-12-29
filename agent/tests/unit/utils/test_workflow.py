import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from typing import Unpack, cast
from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import GraphOutput
from pytest_mock import MockerFixture

from assistant_agent.utils import workflow
from assistant_agent.utils.absclass import (
    ActiveEmitter,
    AgentInvocation,
    HistoryRecord,
    HistoryStore,
    Receiver,
)
from assistant_agent.utils.context import CommonContext, InvocationContext
from assistant_agent.utils.workflow import (
    SUMMARY_HANDOFF_TMPL,
    Agent,
    BroadcastPipe,
    HistoryCompressor,
    LogWriter,
    MergePipe,
    StatefulAgent,
)

_TIMEOUT_SECONDS = 5


type _CreateStatefulAgent = Callable[
    [Agent, HistoryStore, HistoryCompressor], tuple[StatefulAgent, asyncio.Queue[AgentInvocation]]
]


@pytest.fixture()
async def create_stateful_agent() -> AsyncIterator[_CreateStatefulAgent]:
    """StatefulAgent を作る関数を返し、作った StatefulAgent をテスト終了時に停止する.

    関数は、StatefulAgent と、その応答を受け取るキューを返す。停止を後始末に任せるため、
    テストが途中で失敗しても、ワーカースレッドの処理が残らない。
    """
    created: list[StatefulAgent] = []

    def create(
        agent: Agent, history: HistoryStore, compressor: HistoryCompressor
    ) -> tuple[StatefulAgent, asyncio.Queue[AgentInvocation]]:
        replies: asyncio.Queue[AgentInvocation] = asyncio.Queue()
        stateful_agent = StatefulAgent(agent, history, compressor, "sample")
        stateful_agent.receiver = MagicMock(spec=Receiver)
        stateful_agent.receiver.on_received.side_effect = replies.put_nowait
        created.append(stateful_agent)
        return stateful_agent, replies

    yield create
    for stateful_agent in created:
        stateful_agent.stop()
        await stateful_agent.wait_until_stopped()


class _DummyActiveEmitter(ActiveEmitter):
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class TestBroadcastPipe:
    def test_construct_01(self):
        """BroadcastPipe が src の発信を dst 全要素へ配信することを確認.

        観点1: src にメッセージを流すと dst の全要素の on_received() が呼ばれる
        """
        # 試験準備
        src = _DummyActiveEmitter()
        dst1, dst2 = MagicMock(spec=Receiver), MagicMock(spec=Receiver)
        invocation = _invocation("hello")

        # 試験実施
        BroadcastPipe(src, [dst1, dst2])
        src.emit(invocation)

        # 結果検証
        # 観点1
        dst1.on_received.assert_called_once_with(invocation)
        dst2.on_received.assert_called_once_with(invocation)


class TestMergePipe:
    def test_construct_01(self):
        """MergePipe が src 複数の発信を dst 1つへ集約することを確認.

        観点1: src1・src2 それぞれにメッセージを流すと、両方とも dst.on_received() が呼ばれる
        """
        # 試験準備
        src1, src2 = _DummyActiveEmitter(), _DummyActiveEmitter()
        dst = MagicMock(spec=Receiver)
        invocation1 = _invocation("hello1")
        invocation2 = _invocation("hello2")

        # 試験実施
        MergePipe([src1, src2], dst)
        src1.emit(invocation1)
        src2.emit(invocation2)

        # 結果検証
        # 観点1
        dst.on_received.assert_any_call(invocation1)
        dst.on_received.assert_any_call(invocation2)
        assert dst.on_received.call_count == 2


class TestAgent:
    async def test_ainvoke_01(self):
        """入力をグラフへ渡し、ツール呼び出しから最終応答までの生成分だけを返すこと.

        観点1: 渡した messages が順にグラフへ渡されること
        観点2: 戻り値が生成メッセージ（ツール呼び出し、ツール結果、最終応答）のみであること
        観点3: 応答の reasoning ブロックが加工されずに返ること
        観点4: 入力に ID が重複するメッセージが含まれても、戻り値が生成分のみで、
            呼び出し元の入力の ID が変更されないこと
        """
        # 試験準備
        inputs = [
            HumanMessage("古い入力", id="same"),
            AIMessage("古い応答", id="previous"),
            HumanMessage("新しい入力", id="same"),
        ]
        generated = [
            AIMessage(
                "",
                tool_calls=[{"name": "lookup", "args": {}, "id": "call-1"}],
                id="tool-call",
            ),
            ToolMessage("検索結果", tool_call_id="call-1", id="tool-result"),
            AIMessage(
                [{"type": "reasoning", "summary": []}, {"type": "text", "text": "応答"}],
                id="answer",
            ),
        ]
        received: list[BaseMessage] = []

        async def respond(state: MessagesState):
            received.extend(state["messages"])
            return {"messages": generated}

        graph = StateGraph(MessagesState).add_node(respond).add_edge(START, "respond").compile()
        agent = Agent(graph, {}, "sample")

        # 試験実施
        result = await agent.ainvoke(inputs)

        # 結果検証
        # 観点1: 渡した messages が順にグラフへ渡されること
        assert [message.content for message in received] == [message.content for message in inputs]
        # 観点2: 戻り値が生成メッセージ（ツール呼び出し、ツール結果、最終応答）のみであること
        # 観点3: 応答の reasoning ブロックが加工されずに返ること
        assert result == generated
        # 観点4: ID が重複する入力でも、戻り値が生成分のみで、入力の ID が変わらないこと
        assert [message.id for message in inputs] == ["same", "previous", "same"]

    async def test_ainvoke_02(self):
        """組み立て時の context、呼び出し時の context、agent_id をグラフへ渡すこと.

        観点1: グラフの context に、組み立て時の context、呼び出し時の context、
            自身の agent_id が含まれること
        """
        # 試験準備
        graph = MagicMock(spec=CompiledStateGraph)
        graph.ainvoke.side_effect = lambda input, **_: GraphOutput(
            value={"messages": [*input["messages"], AIMessage("応答")]}
        )
        services = cast(CommonContext, {"sample_retriever": "retriever"})
        agent = Agent(graph, services, "sample")

        # 試験実施
        await agent.ainvoke([HumanMessage("入力")], {"request_id": "turn"})

        # 結果検証
        # 観点1
        assert graph.ainvoke.call_args.kwargs["context"] == {
            "sample_retriever": "retriever",
            "request_id": "turn",
            "agent_id": "sample",
        }

    async def test_ainvoke_03(self):
        """グラフの例外を呼び出し元へ送出すること.

        観点1: グラフの実行中の例外が呼び出し元へ送出されること
        """
        # 試験準備
        graph = MagicMock(spec=CompiledStateGraph)
        graph.ainvoke.side_effect = ValueError("実行エラー")
        agent = Agent(graph, {}, "sample")

        # 試験実施、結果検証
        # 観点1
        with pytest.raises(ValueError, match="実行エラー"):
            await agent.ainvoke([HumanMessage("入力")])

    async def test_ainvoke_04(self):
        """空の入力ではグラフを実行せず例外を送出すること.

        観点1: messages が空の場合、グラフを実行せず ValueError が送出されること
        """
        # 試験準備
        graph = MagicMock(spec=CompiledStateGraph)
        agent = Agent(graph, {}, "sample")

        # 試験実施、結果検証
        # 観点1
        with pytest.raises(ValueError, match="messages"):
            await agent.ainvoke([])
        graph.ainvoke.assert_not_called()

    def test_agent_id_01(self):
        """コンストラクタに渡した agent_id を返すこと.

        観点1: agent_id がコンストラクタに渡した値と一致すること
        """
        # 試験準備
        agent = Agent(MagicMock(spec=CompiledStateGraph), {}, "sample")

        # 試験実施、結果検証
        # 観点1
        assert agent.agent_id == "sample"


class TestStatefulAgent:
    async def test_on_received_01(
        self,
        history_store: HistoryStore,
        create_stateful_agent: _CreateStatefulAgent,
    ):
        """履歴を付与し、今回の入力と生成分を保存して最終応答を配信すること.

        観点1: 読み出した履歴の後ろに入力を連結して Agent.ainvoke() を呼ぶこと
        観点2: 最終応答が、入力の context を引き継いで配信されること
        観点3: 入力と生成メッセージ（ツール呼び出し、ツール結果、reasoning ブロック）が
            そのまま履歴へ追記されること
        """
        # 試験準備
        old_message = HumanMessage("以前の入力")
        await history_store.append("sample", [old_message])
        generated = [
            AIMessage("", tool_calls=[{"name": "lookup", "args": {}, "id": "call-1"}]),
            ToolMessage("検索結果", tool_call_id="call-1"),
            AIMessage([{"type": "reasoning", "summary": []}, "応答"]),
        ]
        agent = MagicMock(spec=Agent)
        agent.ainvoke.return_value = generated
        compressor = self._no_compression()
        stateful_agent, replies = create_stateful_agent(agent, history_store, compressor)
        invocation = _invocation("新着", request_id="new")
        message = invocation["input"]["messages"][0]

        # 試験実施
        stateful_agent.start()
        stateful_agent.on_received(invocation)
        response = await asyncio.wait_for(replies.get(), timeout=_TIMEOUT_SECONDS)

        # 結果検証
        # 観点1
        agent.ainvoke.assert_awaited_once_with([old_message, message], invocation["context"])
        # 観点2
        assert response == {
            "input": {"messages": [generated[-1]]},
            "context": invocation["context"],
        }
        # 観点3: 入力と生成メッセージがそのまま履歴へ追記されること
        _, records = await history_store.load("sample")
        assert [row.message for row in records] == [old_message, message, *generated]

    async def test_on_received_02(
        self,
        history_store: HistoryStore,
        create_stateful_agent: _CreateStatefulAgent,
        caplog: pytest.LogCaptureFixture,
    ):
        """実行に失敗した入力を保存せず、次の入力を処理すること.

        観点1: 例外発生時、ログが記録され、エラー内容が入力の context を引き継いで配信されること
        観点2: 例外発生時は履歴へ追記されないこと
        観点3: 例外発生後も後続の入力が処理されること
        """
        # 試験準備
        reply = AIMessage("次の応答")
        agent = MagicMock(spec=Agent)
        agent.ainvoke.side_effect = [ValueError("実行エラー"), [reply]]
        compressor = self._no_compression()
        stateful_agent, replies = create_stateful_agent(agent, history_store, compressor)
        invocation = _invocation("失敗", request_id="failed")

        # 試験実施
        stateful_agent.start()
        stateful_agent.on_received(invocation)
        error = await asyncio.wait_for(replies.get(), timeout=_TIMEOUT_SECONDS)

        # 結果検証
        # 観点1
        assert "実行エラー" in caplog.text
        assert error["context"] == invocation["context"]
        assert isinstance(error["input"]["messages"][0], AIMessage)
        # 観点2
        assert await history_store.load("sample") == (None, [])
        # 観点3
        assert await self._send(stateful_agent, replies, "再入力") == reply

    async def test_on_received_03(
        self,
        history_store: HistoryStore,
        create_stateful_agent: _CreateStatefulAgent,
    ):
        """先行入力の処理が終わってから、後続入力を処理すること.

        観点1: 先行入力の処理中は、後続入力の Agent.ainvoke() が呼ばれないこと
        観点2: 後続入力は、先行入力とその応答が保存された履歴を付けて処理されること
        """
        # 試験準備
        entered = asyncio.Event()
        release = asyncio.Event()
        first_invocation = _invocation("最初")
        second_invocation = _invocation("次")
        first = first_invocation["input"]["messages"][0]
        second = second_invocation["input"]["messages"][0]
        reply = AIMessage("応答")

        async def block_first_until_released(messages, _context):
            if messages == [first]:
                entered.set()
                await asyncio.wait_for(release.wait(), timeout=_TIMEOUT_SECONDS)
            return [reply]

        agent = MagicMock(spec=Agent)
        agent.ainvoke.side_effect = block_first_until_released
        compressor = self._no_compression()
        stateful_agent, replies = create_stateful_agent(agent, history_store, compressor)

        # 試験実施、結果検証
        stateful_agent.start()
        stateful_agent.on_received(first_invocation)
        try:
            await asyncio.wait_for(entered.wait(), timeout=_TIMEOUT_SECONDS)
            stateful_agent.on_received(second_invocation)
            await asyncio.sleep(0)
            # 観点1: 先行入力の処理中は、後続入力の Agent.ainvoke() が呼ばれないこと
            assert replies.empty()
            agent.ainvoke.assert_called_once()
        finally:
            release.set()
        await asyncio.wait_for(replies.get(), timeout=_TIMEOUT_SECONDS)
        await asyncio.wait_for(replies.get(), timeout=_TIMEOUT_SECONDS)

        # 観点2: 後続入力は、先行入力とその応答が保存された履歴を付けて処理されること
        agent.ainvoke.assert_called_with([first, reply, second], {})

    async def test_on_received_04(
        self,
        history_store: HistoryStore,
        create_stateful_agent: _CreateStatefulAgent,
    ):
        """自身宛て、またはエージェントの指定がない入力だけを処理すること.

        観点1: context["agent_id"] が自身と不一致の場合、Agent.ainvoke() が呼ばれないこと
        観点2: 一致する場合、または agent_id を含まない場合は処理されること
        """
        # 試験準備
        for_other = _invocation("別の宛先", agent_id="other")
        for_self = _invocation("自身宛て", agent_id="sample")
        for_anyone = _invocation("指定なし")
        agent = MagicMock(spec=Agent)
        agent.ainvoke.return_value = [AIMessage("応答")]
        compressor = self._no_compression()
        stateful_agent, replies = create_stateful_agent(agent, history_store, compressor)

        # 試験実施
        stateful_agent.start()
        stateful_agent.on_received(for_other)
        stateful_agent.on_received(for_self)
        addressed = await asyncio.wait_for(replies.get(), timeout=_TIMEOUT_SECONDS)
        stateful_agent.on_received(for_anyone)
        await asyncio.wait_for(replies.get(), timeout=_TIMEOUT_SECONDS)

        # 結果検証
        # 観点1
        assert agent.ainvoke.call_count == 2
        assert agent.ainvoke.call_args_list[0].args[0] == for_self["input"]["messages"]
        # 観点2
        assert addressed["context"] == for_self["context"]
        assert agent.ainvoke.call_args_list[1].args[0][-1] == for_anyone["input"]["messages"][0]

    async def test_on_received_05(
        self,
        history_store: HistoryStore,
        create_stateful_agent: _CreateStatefulAgent,
        caplog: pytest.LogCaptureFixture,
        mocker: MockerFixture,
    ):
        """圧縮が必要なときに要約を保存し、失敗しても応答を続けること.

        観点1: needs_compression() が偽のとき、compress() が呼ばれず、圧縮のログが出ないこと
        観点2: needs_compression() が真のとき、compress() が返した要約と covered_until が
            保存され、圧縮のログに agent_id、covered_until、Agent 実行のトレース ID だけが
            含まれること
        観点3: compress() が例外を送出しても、要約は保存されず、応答と後続の処理が続くこと
        """
        # 試験準備
        caplog.set_level(logging.INFO, logger="assistant_agent.utils.workflow")
        mocker.patch("mlflow.get_last_active_trace_id", return_value="tr-123")
        summary = HumanMessage("要約", additional_kwargs={"lc_source": "summarization"})
        agent = MagicMock(spec=Agent)
        agent.ainvoke.return_value = [AIMessage("応答")]
        compressor = MagicMock(spec=HistoryCompressor)
        compressor.needs_compression.return_value = False
        stateful_agent, replies = create_stateful_agent(agent, history_store, compressor)
        stateful_agent.start()

        # 試験実施、結果検証
        # 観点1
        await self._send(stateful_agent, replies, "短い入力")
        compressor.compress.assert_not_called()
        assert "Compressed history" not in caplog.text

        # 観点2
        compressor.needs_compression.return_value = True
        compressor.compress.side_effect = lambda _summary, rows: (summary, rows[-1].history_id)
        await self._send(stateful_agent, replies, "圧縮対象")
        previous_summary, records = compressor.compress.call_args.args
        assert previous_summary is None
        assert [row.message.text for row in records] == ["短い入力", "応答", "圧縮対象", "応答"]
        assert await history_store.load("sample") == (summary, [])
        assert (
            "Compressed history (agent_id: sample, "
            f"covered_until: {records[-1].history_id}, trace_id: tr-123)"
        ) in caplog.text

        # 観点3
        compressor.compress.side_effect = ValueError("失敗")
        assert (await self._send(stateful_agent, replies, "失敗する圧縮")).text == "応答"
        saved_summary, records = await history_store.load("sample")
        assert saved_summary == summary
        assert [row.message.text for row in records] == ["失敗する圧縮", "応答"]
        compressor.needs_compression.return_value = False
        assert (await self._send(stateful_agent, replies, "失敗後の入力")).text == "応答"

    async def test_start_01(
        self,
        history_store: HistoryStore,
        create_stateful_agent: _CreateStatefulAgent,
    ):
        """起動と再起動で入力を消費し、二重起動で二重処理しないこと.

        観点1: start() 後に新着を流すと処理されること
        観点2: stop() 中は処理されず、再 start() で停止中の入力も処理されること
        観点3: start() を2回呼んでも二重に処理されないこと
        """
        # 試験準備
        agent = MagicMock(spec=Agent)
        agent.ainvoke.return_value = [AIMessage("応答")]
        compressor = self._no_compression()
        stateful_agent, replies = create_stateful_agent(agent, history_store, compressor)

        # 試験実施、結果検証
        # 観点1
        stateful_agent.start()
        await self._send(stateful_agent, replies, "起動中")

        # 観点2
        stateful_agent.stop()
        await stateful_agent.wait_until_stopped()
        stateful_agent.on_received(_invocation("停止中"))
        await asyncio.sleep(0)
        assert replies.empty()
        stateful_agent.start()

        # 観点3
        stateful_agent.start()
        await asyncio.wait_for(replies.get(), timeout=_TIMEOUT_SECONDS)
        assert agent.ainvoke.call_count == 2

    async def test_stop_01(
        self,
        history_store: HistoryStore,
        create_stateful_agent: _CreateStatefulAgent,
    ):
        """停止時は実行中の処理だけを完了させること.

        観点1: 停止時に実行中の処理の完了を待つこと
        観点2: キューに残った入力の処理を開始しないこと
        """
        # 試験準備
        entered = asyncio.Event()
        release = asyncio.Event()

        async def block_until_released(_messages, _context):
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=_TIMEOUT_SECONDS)
            return [AIMessage("完了")]

        agent = MagicMock(spec=Agent)
        agent.ainvoke.side_effect = block_until_released
        stateful_agent, _ = create_stateful_agent(agent, history_store, self._no_compression())
        stateful_agent.start()
        stateful_agent.on_received(_invocation("実行中"))

        # 試験実施
        try:
            await asyncio.wait_for(entered.wait(), timeout=_TIMEOUT_SECONDS)
            stateful_agent.on_received(_invocation("待機中"))
            stateful_agent.stop()
            stopping = asyncio.create_task(stateful_agent.wait_until_stopped())
            await asyncio.sleep(0)
            # 観点1
            assert not stopping.done()
        finally:
            release.set()
        await asyncio.wait_for(stopping, timeout=_TIMEOUT_SECONDS)

        # 結果検証
        # 観点1: 停止時に実行中の処理の完了を待つこと
        _, records = await history_store.load("sample")
        assert [row.message.text for row in records] == ["実行中", "完了"]
        # 観点2: キューに残った入力の処理を開始しないこと
        agent.ainvoke.assert_called_once()

    @staticmethod
    def _no_compression() -> MagicMock:
        """圧縮が不要と判定する HistoryCompressor の偽物を返す."""
        compressor = MagicMock(spec=HistoryCompressor)
        compressor.needs_compression.return_value = False
        return compressor

    @staticmethod
    async def _send(
        stateful_agent: StatefulAgent, replies: asyncio.Queue[AgentInvocation], text: str
    ) -> BaseMessage:
        """起動中の StatefulAgent に入力を1件送り、配信された最終応答を返す."""
        stateful_agent.on_received(_invocation(text))
        reply = await asyncio.wait_for(replies.get(), timeout=_TIMEOUT_SECONDS)
        return reply["input"]["messages"][-1]


class TestHistoryCompressor:
    def test_needs_compression_01(self):
        """実トークンと概算のいずれかがしきい値を超えたときに圧縮すること.

        max_tokens を、long 1件では超え、short 1件では超えない値とする。

        観点1: 最終応答の total_tokens が max_tokens を超えれば、履歴の概算が小さくても圧縮すること
        観点2: 要約を含む履歴の概算が max_tokens を超えれば、usage_metadata が無くても
            圧縮すること
        観点3: どちらも max_tokens 以下なら圧縮しないこと
        """
        # 試験準備
        short = HumanMessage("短い")
        long = HumanMessage("長い" * 60)
        max_tokens = self._tokens(long) - 1
        compressor = HistoryCompressor(MagicMock(spec=BaseChatModel), max_tokens=max_tokens)
        usage = {"input_tokens": max_tokens, "output_tokens": 1, "total_tokens": max_tokens + 1}

        # 試験実施、結果検証
        # 観点1
        response = AIMessage("応答", usage_metadata=usage)
        assert compressor.needs_compression(response, None, self._records(short))
        # 観点2
        assert compressor.needs_compression(AIMessage("応答"), None, self._records(long))
        assert compressor.needs_compression(AIMessage("応答"), long, self._records(short))
        # 観点3
        assert not compressor.needs_compression(AIMessage("応答"), None, self._records(short))

    async def test_compress_01(self):
        """古いメッセージを前回の要約と合わせて要約し、末尾を残すこと.

        keep_tokens を新しい2件の合計とし、古い2件を要約させる。

        観点1: 返す要約が、LLM の要約文を SUMMARY_HANDOFF_TMPL で包み、lc_source を付けた
            HumanMessage であること
        観点2: covered_until が要約した最後の行の history_id で、それより後が keep_tokens 以内で
            あること
        観点3: 前回の要約が LLM の入力の先頭に含まれること
        観点4: 要約する分が無い場合は None を返し、LLM を呼ばないこと
        """
        # 試験準備
        llm = MagicMock(spec=BaseChatModel)
        llm.ainvoke.return_value = AIMessage(" 今回の要約 ")
        newest = [HumanMessage("新しい入力"), AIMessage("新しい応答")]
        records = self._records(HumanMessage("古い入力" * 20), AIMessage("古い応答" * 20), *newest)
        compressor = HistoryCompressor(llm, keep_tokens=self._tokens(*newest))

        # 試験実施
        result = await compressor.compress(HumanMessage("前回の要約"), records)

        # 結果検証
        assert result is not None
        summary, covered_until = result
        # 観点1
        assert summary == self._summary_message("今回の要約")
        # 観点2
        assert covered_until == records[1].history_id
        # 観点3
        prompt = llm.ainvoke.call_args.args[0]
        assert prompt.index("前回の要約") < prompt.index("古い入力")
        # 観点4
        assert await compressor.compress(None, records[2:]) is None
        assert llm.ainvoke.call_count == 1

    async def test_compress_02(self):
        """境界がツール結果に当たる場合、ツール呼び出しから残すこと.

        keep_tokens をツール結果と最終応答の合計とし、境界をツール結果に当てる。

        観点1: 境界が ToolMessage に当たる場合、対応する AIMessage の直前までが要約され、
            ツール呼び出しと結果が分断されないこと
        """
        # 試験準備
        llm = MagicMock(spec=BaseChatModel)
        llm.ainvoke.return_value = AIMessage("要約")
        tool_call = AIMessage("", tool_calls=[{"name": "lookup", "args": {}, "id": "call-1"}])
        tool_result = ToolMessage("結果" * 45, tool_call_id="call-1")
        final = AIMessage("応答")
        records = self._records(HumanMessage("古い入力" * 120), tool_call, tool_result, final)
        compressor = HistoryCompressor(llm, keep_tokens=self._tokens(tool_result, final))

        # 試験実施
        result = await compressor.compress(None, records)

        # 結果検証
        assert result is not None
        _, covered_until = result
        # 観点1
        assert covered_until == records[0].history_id

    async def test_compress_03(self):
        """要約の入力上限を超える場合、塊に分けて要約を重ねること.

        入力上限を「途中の要約 + 60文字のメッセージ1件」とする。1回目は要約が無いが、
        120文字の first と second を合わせると上限を超えるため、各回が1件ずつになる。

        観点1: LLM が3回呼ばれ、2回目以降の入力の先頭に直前の要約が含まれること
        観点2: 要約対象のすべてのメッセージが、いずれかの LLM の呼び出しに渡されること
        観点3: 最後の要約と、要約した最後の行の history_id を返すこと
        """
        # 試験準備
        llm = MagicMock(spec=BaseChatModel)
        llm.ainvoke.side_effect = [AIMessage("要約甲"), AIMessage("要約乙"), AIMessage("要約丙")]
        first, second, third = "甲" * 120, "乙" * 60, "丙" * 60
        newest = [HumanMessage("新着"), AIMessage("応答")]
        records = self._records(
            HumanMessage(first), HumanMessage(second), HumanMessage(third), *newest
        )
        summary_and_one_message = self._tokens(
            self._summary_message("要約甲"), HumanMessage(second)
        )
        compressor = HistoryCompressor(
            llm, keep_tokens=self._tokens(*newest), input_max_tokens=summary_and_one_message
        )

        # 試験実施
        result = await compressor.compress(None, records)

        # 結果検証
        prompts = [call.args[0] for call in llm.ainvoke.call_args_list]
        # 観点1
        assert len(prompts) == 3
        assert prompts[1].index("要約甲") < prompts[1].index(second)
        assert prompts[2].index("要約乙") < prompts[2].index(third)
        # 観点2: 要約対象のすべてのメッセージが、いずれかの LLM の呼び出しに渡されること
        assert all(
            text in prompt for text, prompt in zip((first, second, third), prompts, strict=True)
        )
        # 観点3: 最後の要約と、要約した最後の行の history_id を返すこと
        assert result is not None
        summary, covered_until = result
        assert summary == self._summary_message("要約丙")
        assert covered_until == records[2].history_id

    async def test_compress_04(self):
        """直前の要約とメッセージ1件が入力上限に収まらない場合、例外を送出すること.

        観点1: メッセージ1件が input_max_tokens に収まらない場合、ValueError が送出されること
        """
        # 試験準備
        message = HumanMessage("甲" * 120)
        compressor = HistoryCompressor(
            MagicMock(spec=BaseChatModel),
            keep_tokens=0,
            input_max_tokens=self._tokens(message) - 1,
        )

        # 試験実施、結果検証
        # 観点1
        with pytest.raises(ValueError, match="入力上限"):
            await compressor.compress(None, self._records(message))

    @staticmethod
    def _records(*messages: BaseMessage) -> list[HistoryRecord]:
        """時系列順の識別子を付けた会話履歴を返す."""
        return [HistoryRecord(f"{index:04}", message) for index, message in enumerate(messages)]

    @staticmethod
    def _tokens(*messages: BaseMessage) -> int:
        """HistoryCompressor と同じ数え方（2文字 = 1トークン）の概算トークン数を返す."""
        return workflow.count_tokens_approximately(messages, chars_per_token=2.0)

    @staticmethod
    def _summary_message(text: str) -> HumanMessage:
        """HistoryCompressor が作る形の要約メッセージを返す."""
        return HumanMessage(
            SUMMARY_HANDOFF_TMPL.format(summary=text),
            additional_kwargs={"lc_source": "summarization"},
        )


class TestLogWriter:
    def test_on_received_01(self, caplog: pytest.LogCaptureFixture):
        """on_received() がメッセージ本文を logging 経由で記録することを確認.

        観点1: on_received() を呼ぶと、logging.getLogger(__name__) にメッセージ本文が INFO レベルで記録されること
        観点2: 複数回呼ぶと、両方の内容が記録に残ること
        """  # noqa: E501
        # 試験準備
        writer = LogWriter()

        # 試験実施
        with caplog.at_level(logging.DEBUG, logger="assistant_agent.utils.workflow"):
            writer.on_received(_invocation("hello"))
            writer.on_received(_invocation("world"))

        # 結果検証
        # 観点1
        assert "hello" in caplog.text
        # 観点2
        assert "world" in caplog.text


def _invocation(text: str, **context: Unpack[InvocationContext]) -> AgentInvocation:
    """1件の HumanMessage と context を持つ入力を返す."""
    return AgentInvocation(input={"messages": [HumanMessage(text)]}, context=context)
