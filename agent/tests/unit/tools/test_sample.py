from unittest.mock import AsyncMock, MagicMock

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import assistant_agent.tools.sample as tools
from assistant_agent.services import SampleRetriever
from tests.helpers import fake_chat_model


async def test_sample_search_01():
    """検索結果が ToolMessage として返ることを確認.

    観点1: search_chunks() が top_k=10, filters=None で呼ばれること
    観点2: content に page_content が含まれ、artifact が search_chunks() の返り値と一致すること
    """
    # 試験準備
    chunks = [Document(id="doc-id-1", page_content="記事本文", metadata={"file_path": "wiki/a.md"})]
    m_store = MagicMock(spec=SampleRetriever)
    m_store.search_chunks = AsyncMock(return_value=chunks)
    agent = create_agent(
        model=fake_chat_model(_search_call(), "完了しました。"),
        tools=[tools.sample_search],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="検索して")]},
        context={"sample_retriever": m_store},
    )

    # 結果検証
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    # 観点1
    m_store.search_chunks.assert_awaited_once_with("アイデア", top_k=10, filters=None)
    # 観点2
    assert "記事本文" in tool_msg.content
    assert tool_msg.artifact is chunks


async def test_sample_search_02():
    """検索に失敗した場合、エラー文字列だけが返ることを確認.

    観点1: ToolMessage.content が例外メッセージであること
    """
    # 試験準備
    m_store = MagicMock(spec=SampleRetriever)
    m_store.search_chunks = AsyncMock(side_effect=RuntimeError("検索できません"))
    agent = create_agent(
        model=fake_chat_model(_search_call(), "完了しました。"),
        tools=[tools.sample_search],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="検索して")]},
        context={"sample_retriever": m_store},
    )

    # 結果検証
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    # 観点1
    assert "検索できません" in tool_msg.content


def _search_call() -> AIMessage:
    """sample_search を呼び出す AIMessage を返す."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "sample_search",
                "args": {"search_query": "アイデア"},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
