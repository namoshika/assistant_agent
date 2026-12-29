import asyncio
import logging
import uuid
from collections.abc import Iterable, Sequence
from typing import Any

import mlflow
from langchain.agents.middleware.summarization import DEFAULT_SUMMARY_PROMPT
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, get_buffer_string
from langgraph.graph.state import CompiledStateGraph
from mlflow.entities import SpanType

from assistant_agent.utils.absclass import (
    ActiveEmitter,
    AgentInvocation,
    Emitter,
    HistoryRecord,
    HistoryStore,
    Receiver,
)
from assistant_agent.utils.context import CommonContext, InvocationContext

SUMMARY_HANDOFF_TMPL = """\
You are in the middle of a conversation that has been summarized.

<summary>
{summary}
</summary>
"""


class Agent:
    """渡されたメッセージでグラフを一度実行し、今回の生成分を返す."""

    def __init__(
        self,
        lc_agent: CompiledStateGraph[Any, Any, Any, Any],
        context: CommonContext,
        agent_id: str,
    ) -> None:
        """グラフと実行時コンテキストを設定する."""
        self._agent = lc_agent
        self._agent_id = agent_id
        self._context = context.copy()

    @property
    def agent_id(self) -> str:
        """このエージェントの識別子を返す."""
        return self._agent_id

    async def ainvoke(
        self, messages: Sequence[BaseMessage], context: InvocationContext | None = None
    ) -> list[BaseMessage]:
        """グラフを一度実行し、ツール呼び出しから最終応答までを返す.

        Args:
            messages: 会話履歴と新着入力を時系列順に並べたメッセージ。
            context: 入力ごとの付帯情報。グラフのコンテキストに加える。

        Returns:
            この呼び出しで生成されたメッセージ（ツール呼び出し、ツール結果、最終応答）。
            末尾が最終応答となる。

        Raises:
            ValueError: messages が空の場合。
        """
        if not messages:
            raise ValueError("messages が空です")
        # グラフは同じ ID のメッセージを上書きするため、入力の複製に別の ID を付ける。
        inputs = [message.model_copy(update={"id": str(uuid.uuid4())}) for message in messages]
        runtime_context = self._context | (context or {}) | {"agent_id": self._agent_id}

        with mlflow.start_span("Agent", span_type=SpanType.CHAT_MODEL) as span:
            mlflow.update_current_trace(metadata={"mlflow.trace.session": self._agent_id})
            span.set_inputs({"messages": [{"role": "user", "content": inputs[-1].text}]})

            result = await self._agent.ainvoke(
                input={"messages": inputs}, context=runtime_context, version="v2"
            )

            output: list[BaseMessage] = result.value["messages"]
            last_input = next(i for i, message in enumerate(output) if message.id == inputs[-1].id)
            output = output[last_input + 1 :]

            span.set_outputs({"messages": [{"role": "assistant", "content": output[-1].text}]})
            return output


class StatefulAgent(ActiveEmitter, Receiver):
    """Agent に会話履歴を渡し、生成したメッセージを保存して応答を配信する."""

    def __init__(
        self,
        agent: Agent,
        history: HistoryStore,
        compressor: HistoryCompressor,
        agent_id: str,
    ) -> None:
        """履歴を使って入力を直列処理できるよう初期化する.

        Args:
            agent: 会話履歴を付与して呼び出すステートレスな Agent。
            history: 会話履歴の保存先。
            compressor: 会話履歴の圧縮の要否を判定し、要約を作る。
            agent_id: 会話履歴を区別し、宛先の入力を選別する識別子。
        """
        super().__init__()
        self._agent = agent
        self._history = history
        self._compressor = compressor
        self._agent_id = agent_id

        self._queue: asyncio.Queue[AgentInvocation] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._logger = logging.getLogger(__name__)

    @property
    def agent(self) -> Agent:
        """履歴を付与せずに呼び出せる Agent を返す."""
        return self._agent

    def on_received(self, invocation: AgentInvocation) -> None:
        """受信した入力をキューに積む."""
        self._queue.put_nowait(invocation)

    def start(self) -> None:
        """新着の処理を開始する（起動済みなら何もしない）."""
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._consume())

    def stop(self) -> None:
        """新着の処理を停止する."""
        if self._task is not None and not self._task.done() and not self._task.cancelling():
            self._task.cancel()

    async def wait_until_stopped(self) -> None:
        """stop() 後に実行中の処理の終了を待つ."""
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _consume(self) -> None:
        """キューの入力を1件ずつ処理し、最終応答を配信し続ける.

        前の入力の処理が終わるまで次の入力を取り出さないため、会話履歴の読み出しから
        追記・圧縮までが入力間で重ならない。
        """
        while True:
            invocation = await self._queue.get()
            context = invocation["context"]
            # 他のエージェント宛ての入力は無視する（agent_id が無い入力は全エージェント宛て）。
            agent_id = context.get("agent_id")
            if agent_id is not None and agent_id != self._agent_id:
                continue

            # stop() で止められても実行中の処理を最後まで行うため、別タスクにして待つ。
            worker = asyncio.create_task(self._consume_one(invocation))
            try:
                response = await asyncio.shield(worker)
            except asyncio.CancelledError:
                # stop() で止められても、実行中の処理は最後まで待ってから終了する。
                await asyncio.gather(worker, return_exceptions=True)
                raise

            self.emit(AgentInvocation(input={"messages": [response]}, context=context))

    async def _consume_one(self, invocation: AgentInvocation) -> BaseMessage:
        """入力1件を処理し、最終応答を返す.

        処理の流れ:
        1. DB から会話履歴（最新の要約と、それ以降のメッセージ）を読み出す
        2. 会話履歴の後ろに入力を連結して Agent を呼ぶ
        3. 入力と生成メッセージ（ツール呼び出し・ツール結果・最終応答）を DB へ追記し、
           追記した行を手元の会話履歴に加える
        4. 手元の会話履歴の圧縮が必要なら、HistoryCompressor が作った要約を DB へ保存する
           （DB は読み直さない）

        1〜3 の失敗は DB に追記せず、4 の失敗はログに残すだけとする（次のターンで再び
        圧縮を試みる）。

        Args:
            invocation: 処理する入力。

        Returns:
            最終応答。1〜3 が失敗した場合はエラー内容の AIMessage。
        """
        try:
            inputs = invocation["input"]["messages"]
            self._logger.info(f"Consume a message (agent_id: {self._agent_id})")

            summary, records = await self._history.load(self._agent_id)
            history = _to_messages(summary, records)
            generated = await self._agent.ainvoke([*history, *inputs], invocation["context"])
            # 圧縮の LLM 呼び出しが別のトレースを作る場合に備え、Agent 実行のトレースを先に控える。
            trace_id = mlflow.get_last_active_trace_id(thread_local=True)
            appended = await self._history.append(self._agent_id, [*inputs, *generated])
        except Exception:
            message = f"Exception during execution (agent_id: {self._agent_id})"
            self._logger.exception(message)
            return AIMessage(content=message)

        response = generated[-1]
        records = [*records, *appended]
        try:
            if self._compressor.needs_compression(response, summary, records):
                compressed = await self._compressor.compress(summary, records)
                if compressed is not None:
                    await self._history.add_summary(self._agent_id, *compressed)
                    self._logger.info(
                        f"Compressed history (agent_id: {self._agent_id}, "
                        f"covered_until: {compressed[1]}, trace_id: {trace_id})"
                    )
        except Exception:
            self._logger.exception(f"Failed to summarize history (agent_id: {self._agent_id})")

        return response


class HistoryCompressor:
    """会話履歴が長くなったときに、古い部分を置き換える要約を作る.

    パイプラインを長時間動かすための StatefulAgent の関連クラス。DB と agent_id を持たず、
    保存する内容を返すだけとする。
    """

    def __init__(
        self,
        llm: BaseChatModel,
        *,
        max_tokens: int = 600_000,
        keep_tokens: int = 130_000,
        input_max_tokens: int = 640_000,
    ) -> None:
        """要約に使う LLM と、圧縮のトークン数を設定する.

        Args:
            llm: 会話履歴の要約に使う LLM。
            max_tokens: 会話履歴を圧縮するしきい値（実トークン）。
            keep_tokens: 圧縮時に原文で残す末尾のトークン数。
            input_max_tokens: 要約1回あたりに渡す履歴の上限。
        """
        self._llm = llm
        self._max_tokens = max_tokens
        self._keep_tokens = keep_tokens
        self._input_max_tokens = input_max_tokens

    def needs_compression(
        self, response: BaseMessage, summary: BaseMessage | None, records: list[HistoryRecord]
    ) -> bool:
        """会話履歴を圧縮するかを判定する.

        実トークン（最終応答の total_tokens）と、会話履歴の概算のいずれかが
        max_tokens を超えた場合に圧縮する。usage_metadata が無い応答や、Agent 内で
        deepagents の要約が働いてプロンプトが縮んだ応答に備え、概算でも判定する。

        Args:
            response: 最終応答。
            summary: 前回の要約。無い場合は None。
            records: 今回のターンを追記した後の、前回の要約の範囲より後のメッセージ。

        Returns:
            圧縮する場合は True。
        """
        usage = response.usage_metadata if isinstance(response, AIMessage) else None
        threshold_1 = usage is not None and usage["total_tokens"] > self._max_tokens
        threshold_2 = self._count_tokens(_to_messages(summary, records)) > self._max_tokens
        return threshold_1 or threshold_2

    async def compress(
        self, summary: BaseMessage | None, records: list[HistoryRecord]
    ) -> tuple[BaseMessage, str] | None:
        """会話履歴の古い部分を置き換える要約を作る.

        保存は呼び出し側が HistoryStore.add_summary() で行う。

        Args:
            summary: 前回の要約。無い場合は None。
            records: 前回の要約の範囲より後のメッセージ（時系列順）。

        Returns:
            新しい要約メッセージと、要約した最後の行の history_id（covered_until）。
            要約する分が無い場合は None。

        Raises:
            ValueError: 直前の要約とメッセージ1件が input_max_tokens に収まらない場合。
        """
        to_summarize, _ = self._split_for_summary(records)
        if not to_summarize:
            return None

        new_summary = await self._summarize(summary, [record.message for record in to_summarize])
        return new_summary, to_summarize[-1].history_id

    def _split_for_summary(
        self, records: list[HistoryRecord]
    ) -> tuple[list[HistoryRecord], list[HistoryRecord]]:
        """会話履歴を、要約する分と原文のまま残す分に分ける.

        末尾から keep_tokens に収まるメッセージを残す。残す分の先頭がツール結果
        （ToolMessage）の場合は、対応するツール呼び出し（AIMessage）から残し、呼び出しと結果を
        分断しない。このため、残す量は keep_tokens をツール呼び出しと結果の
        1組分まで超えうる。

        Args:
            records: 要約の範囲より後のメッセージ（時系列順）。

        Returns:
            要約する分と、残す分。
        """
        newest_first = [record.message for record in reversed(records)]
        boundary = len(records) - self._count_within(newest_first, self._keep_tokens)

        first_kept = records[boundary].message if boundary < len(records) else None
        if isinstance(first_kept, ToolMessage):
            call_index = self._find_tool_call(records[:boundary], first_kept.tool_call_id)
            if call_index is not None:
                boundary = call_index

        return records[:boundary], records[boundary:]

    @staticmethod
    def _find_tool_call(records: list[HistoryRecord], tool_call_id: str) -> int | None:
        """ツール結果に対応するツール呼び出し（AIMessage）の位置を返す.

        Args:
            records: 探す範囲の会話履歴（時系列順）。
            tool_call_id: ツール結果の tool_call_id。

        Returns:
            ツール呼び出しの位置。見つからない場合は None。
        """
        for index, record in reversed(list(enumerate(records))):
            message = record.message
            if isinstance(message, AIMessage) and any(
                call["id"] == tool_call_id for call in message.tool_calls
            ):
                return index
        return None

    async def _summarize(
        self, summary: BaseMessage | None, messages: list[BaseMessage]
    ) -> BaseMessage:
        """前回の要約と要約対象のメッセージから、新しい要約メッセージを作って返す.

        1回の LLM 呼び出しに渡す量が input_max_tokens を超えないよう、古い側から
        塊に分けて順に要約を重ねる（「前回の要約 + 塊1」を要約し、「その要約 + 塊2」を
        要約する、…）。要約対象のメッセージはすべていずれかの呼び出しに渡され、落ちない。

        Args:
            summary: 前回の要約。無い場合は None。
            messages: 要約対象のメッセージ（時系列順、1件以上）。

        Returns:
            新しい要約メッセージ。

        Raises:
            ValueError: 直前の要約とメッセージ1件が input_max_tokens に収まらない場合。
        """
        rest = messages
        while True:
            previous = [summary] if summary is not None else []
            budget = self._input_max_tokens - self._count_tokens(previous)
            chunk_size = self._count_within(rest, budget)
            if chunk_size == 0:
                raise ValueError("直前の要約と履歴1件が要約の入力上限に収まりません")

            summary = await self._summarize_chunk(summary, rest[:chunk_size])
            rest = rest[chunk_size:]
            if not rest:
                return summary

    async def _summarize_chunk(
        self, summary: BaseMessage | None, chunk: list[BaseMessage]
    ) -> BaseMessage:
        """直前の要約と塊を1回の LLM 呼び出しで要約し、要約メッセージを返す.

        要約メッセージは SUMMARY_HANDOFF_TMPL で包んだ HumanMessage とする。lc_source は、
        Agent 内で deepagents の要約が働いた際に、このメッセージを退避対象から除かせるための
        印である。

        Args:
            summary: 直前の要約。無い場合は None。
            chunk: 要約対象のメッセージの塊（時系列順）。

        Returns:
            要約メッセージ。
        """
        previous = [summary] if summary is not None else []
        formatted = get_buffer_string([*previous, *chunk], format="xml")
        response = await self._llm.ainvoke(DEFAULT_SUMMARY_PROMPT.format(messages=formatted))
        return HumanMessage(
            content=SUMMARY_HANDOFF_TMPL.format(summary=response.text.strip()),
            additional_kwargs={"lc_source": "summarization"},
        )

    @classmethod
    def _count_within(cls, messages: Iterable[BaseMessage], budget: int) -> int:
        """先頭から順に、概算トークン数の合計が budget に収まるメッセージの件数を返す."""
        count = 0
        for message in messages:
            budget -= cls._count_tokens([message])
            if budget < 0:
                break
            count += 1
        return count

    @staticmethod
    def _count_tokens(messages: Sequence[BaseMessage]) -> int:
        """メッセージの概算トークン数を返す（境界と要約の塊の計算はすべてこれで数える）."""
        # 日本語の実トークンは概算（4文字 = 1トークン）の約2倍のため、2文字 = 1トークンで数える
        return count_tokens_approximately(messages, chars_per_token=2.0)


def _to_messages(summary: BaseMessage | None, records: list[HistoryRecord]) -> list[BaseMessage]:
    """要約、メッセージの順に並べた会話履歴（Agent に渡す形）を返す."""
    head = [summary] if summary is not None else []
    return [*head, *(record.message for record in records)]


class BroadcastPipe(Receiver):
    """Emitter 1つと Receiver 複数を1対nで接続する（1対1の接続にも使う）."""

    def __init__(self, src: Emitter, dst: list[Receiver]):
        """src（発信元）から dst（受信先の一覧）への配線を構成する."""
        src.receiver = self
        self._dst = dst

    def on_received(self, invocation: AgentInvocation) -> None:
        """発信元から受け取ったメッセージを dst の全要素へ配信する."""
        for d in self._dst:
            d.on_received(invocation)


class MergePipe(Receiver):
    """Emitter 複数と Receiver 1つをn対1で接続する."""

    def __init__(self, src: list[Emitter], dst: Receiver):
        """src（発信元の一覧）から dst（受信先）への配線を構成する."""
        self._dst = dst
        for s in src:
            s.receiver = self

    def on_received(self, invocation: AgentInvocation) -> None:
        """いずれかの発信元から受け取ったメッセージを dst へ中継する."""
        self._dst.on_received(invocation)


class LogWriter(Receiver):
    """受け取ったメッセージを logging 経由で記録する（ハンドラ設定は呼び出し側が行う）."""

    def __init__(self) -> None:
        """LogWriter を初期化."""
        super().__init__()
        self._logger = logging.getLogger(__name__)

    def on_received(self, invocation: AgentInvocation) -> None:
        """メッセージ本文を INFO レベルで記録する."""
        content = invocation["input"]["messages"][-1].content
        self._logger.debug(f"Called agent (trace_id: {mlflow.get_active_trace_id()}):\n{content}")
