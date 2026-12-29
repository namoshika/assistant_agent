from collections.abc import Awaitable, Callable

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pytest_mock import MockerFixture

from assistant_agent.services.history import HistoryService
from assistant_agent.store import PostgresStoreConnector
from assistant_agent.utils.workflow import Agent, HistoryCompressor, StatefulAgent

_REPLY_TIMEOUT_SECONDS = 90


class TestStatefulAgent:
    @pytest.mark.integration
    async def test_on_received_01(
        self,
        llm: BaseChatModel,
        pg_conn: PostgresStoreConnector,
        pg_entity_history: type,
        mocker: MockerFixture,
        receive_reply: Callable[[StatefulAgent, BaseMessage, float], Awaitable[BaseMessage]],
    ) -> None:
        """DB に保存した履歴を圧縮し、作り直した StatefulAgent が要約から会話を継続すること.

        観点1: しきい値を超えると、要点を含む要約が load() の要約として返ること
        観点2: 圧縮後のターンで、要約が Agent.ainvoke() へ渡る messages の先頭に含まれ、
            実 LLM が応答すること
        観点3: 同じ agent_id で作り直した StatefulAgent が、DB の履歴を引き継いで応答すること
        """
        # 試験準備
        engine = pg_conn.get_engine()
        history = HistoryService(pg_entity_history, engine)
        agent = Agent(create_agent(llm), {}, "sample")
        stateful = StatefulAgent(agent, history, HistoryCompressor(llm), "sample")
        always_compress = HistoryCompressor(llm, max_tokens=1, keep_tokens=25)
        compacting = StatefulAgent(agent, history, always_compress, "sample")

        # 試験実施
        await receive_reply(
            stateful,
            HumanMessage(
                "私の好きな花は「ひまわり」です。この好みを覚えて「了解」とだけ返してください。"
            ),
            _REPLY_TIMEOUT_SECONDS,
        )
        await receive_reply(
            compacting,
            HumanMessage("この発言への返事は「了解」のみにしてください。"),
            _REPLY_TIMEOUT_SECONDS,
        )

        # 結果検証
        # 観点1
        summary, _ = await history.load("sample")
        assert summary is not None
        assert summary.additional_kwargs["lc_source"] == "summarization"
        assert "ひまわり" in summary.text

        # 観点2: 要約が Agent.ainvoke() へ渡る messages の先頭に含まれ、実 LLM が応答すること
        # 観点3: 同じ agent_id で作り直した StatefulAgent が、DB の履歴を引き継いで応答すること
        next_agent = Agent(create_agent(llm), {}, "sample")
        invoke = mocker.spy(next_agent, "ainvoke")
        reloaded = HistoryService(pg_entity_history, engine)
        restarted = StatefulAgent(next_agent, reloaded, HistoryCompressor(llm), "sample")

        reply = await receive_reply(
            restarted,
            HumanMessage("私が好きだと伝えた花は何ですか？花の名前だけを返してください。"),
            _REPLY_TIMEOUT_SECONDS,
        )

        assert invoke.call_args.args[0][0] == summary
        assert "ひまわり" in reply.text
