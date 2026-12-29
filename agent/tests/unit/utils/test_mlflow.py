from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from mlflow.types.agent import ChatAgentMessage
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentStreamEvent,
)
from mlflow.types.responses_helpers import Message

from assistant_agent.utils.context import CommonContext
from assistant_agent.utils.mlflow import ChatAgentAdapter, LangGraphResponsesAgent
from assistant_agent.utils.workflow import Agent


class TestLangGraphResponsesAgent:
    def test_predict_01(self):
        """推論 (同期) を正しく呼び出せるか確認.

        観点1: 入力が Chat Completions 形式に変換され、stream_mode=["updates"] で
            エージェントへ渡ること
        観点2: updates/messages 混在出力のうち、updates モードの done イベントのみが
            output に収集されること（messages モードの差分は含まれない）
        """
        # 試験準備
        m_agent = MagicMock(spec=CompiledStateGraph)
        m_agent.stream.return_value = iter(self._make_mixed_stream())
        m_context = MagicMock(spec=CommonContext)
        request = ResponsesAgentRequest(input=[Message(role="user", content="hello")])
        wrapper = LangGraphResponsesAgent(m_agent, m_context)

        # 試験実施
        result = wrapper.predict(request)

        # 結果検証
        # 観点1
        m_agent.stream.assert_called_once_with(
            {"messages": [{"role": "user", "content": "hello"}]},
            {"recursion_limit": 100},
            context=m_context,
            stream_mode=["updates"],
        )
        # 観点2
        assert len(result.output) == 1
        assert result.output[0].type == "message"

    def test_predict_stream_01(self):
        """推論 (ストリーム) を正しく呼び出せるか確認.

        観点1: 入力が Chat Completions 形式に変換され、stream_mode=["updates"] で
            エージェントへ渡ること
        観点2: updates/messages 混在出力が ResponsesAgentStreamEvent として yield されること
            （updates モードの AIMessage は response.output_item.done、messages モードの
            AIMessageChunk は response.output_text.delta）
        """
        # 試験準備
        m_agent = MagicMock(spec=CompiledStateGraph)
        m_agent.stream.return_value = iter(self._make_mixed_stream())
        m_context = MagicMock(spec=CommonContext)
        request = ResponsesAgentRequest(input=[Message(role="user", content="hello")])
        wrapper = LangGraphResponsesAgent(m_agent, m_context)

        # 試験実施
        events = list(wrapper.predict_stream(request))

        # 結果検証
        # 観点1
        m_agent.stream.assert_called_once_with(
            {"messages": [{"role": "user", "content": "hello"}]},
            {"recursion_limit": 100},
            context=m_context,
            stream_mode=["updates"],
        )
        # 観点2
        assert all(isinstance(e, ResponsesAgentStreamEvent) for e in events)
        done_events = [e for e in events if e.type == "response.output_item.done"]
        delta_events = [e for e in events if e.type == "response.output_text.delta"]
        assert len(done_events) == 1
        assert len(delta_events) == 1
        assert (
            delta_events[0].delta  # pyright: ignore[reportAttributeAccessIssue]
            == "streaming text"
        )

    @staticmethod
    def _make_mixed_stream():
        """updates/messages 混在のストリームデータを返すヘルパー."""
        ai_msg = AIMessage(content="agent response")
        ai_chunk = AIMessageChunk(
            content=[{"type": "text", "text": "streaming text"}], id="chunk-1"
        )
        return [
            ("updates", {"node": {"messages": [ai_msg]}}),
            ("messages", (ai_chunk, None)),
        ]


class TestChatAgentAdapter:
    async def test_predict_01(self):
        """入力を変換し、最終応答のテキストだけを1件返すこと.

        観点1: ChatAgentMessage が BaseMessage に変換されて Agent.ainvoke() へ渡ること
        観点2: Agent.ainvoke() の戻り値の末尾の本文テキストだけが、1件の assistant メッセージとして
            返ること（途中のツール呼び出しと reasoning ブロックは含まない）
        """
        # 試験準備
        agent = MagicMock(spec=Agent)
        agent.ainvoke.return_value = [
            AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "lookup-1"}]),
            ToolMessage(content="検索結果", tool_call_id="lookup-1"),
            AIMessage(
                id="answer",
                content=[
                    {"type": "reasoning", "summary": []},
                    {"type": "text", "text": "最終応答"},
                ],
            ),
        ]
        messages = [ChatAgentMessage(role="user", content="こんにちは")]
        adapter = ChatAgentAdapter(agent)

        # 試験実施
        result = await adapter.predict(messages)

        # 結果検証
        # 観点1
        agent.ainvoke.assert_awaited_once_with([HumanMessage(content="こんにちは")])
        # 観点2
        assert result.messages == [
            ChatAgentMessage(id="answer", role="assistant", content="最終応答")
        ]
