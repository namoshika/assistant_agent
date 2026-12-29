from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

import assistant_agent.tools.obsidian as tools
from assistant_agent.services import ObsidianRetriever
from assistant_agent.tools.obsidian import DateFilter
from tests.helpers import fake_chat_model


def test_date_filter_01():
    """DateFilter の gte, lte 排他制約を確認.

    観点1: gte のみ指定した場合は生成できること
    観点2: lte のみ指定した場合は生成できること
    観点3: gte と lte を同時に指定した場合は ValidationError となること
    """
    # 試験実施、結果検証
    # 観点1
    DateFilter(gte="2025-01-01 00:00:00")  # pyright: ignore[reportCallIssue]
    # 観点2
    DateFilter(lte="2025-01-01 00:00:00")  # pyright: ignore[reportCallIssue]
    # 観点3
    with pytest.raises(ValidationError):
        DateFilter(gte="2025-01-01 00:00:00", lte="2025-12-31 00:00:00")  # pyright: ignore[reportCallIssue]


async def test_obsidian_vault_search_01():
    """Obsidian vault をベクトル検索し、ToolMessage として結果を返せるか確認.

    観点1: full_fetch=False のとき search_chunks() が top_k=10, filters=None で呼ばれる
    観点2:
        結果が ToolMessage として返り、content に document_id と page_content が含まれ、
        artifact が search_chunks() の返り値と一致する
    """
    # 試験準備
    chunks = [
        Document(
            id="doc-id-1",
            page_content="ノート本文",
            metadata={"document_id": "doc-id-1", "file_path": "notes/idea.md"},
        )
    ]
    m_store = MagicMock(spec=ObsidianRetriever)
    m_store.search_chunks = AsyncMock(return_value=chunks)

    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "obsidian_vault_search",
                "args": {"search_query": "アイデア", "filters": None, "full_fetch": False},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.obsidian_vault_search],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="アイデアを検索して")]},
        context={"obsidian_retriever": m_store},
    )

    # 結果検証
    # 観点1: full_fetch=False のとき search_chunks() が top_k=10, filters=None で呼ばれる
    m_store.search_chunks.assert_awaited_once_with("アイデア", top_k=10, filters=None)

    # 観点2: content に document_id と page_content が含まれ、artifact が返り値と一致する
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "doc-id-1" in tool_msg.content
    assert "ノート本文" in tool_msg.content
    assert tool_msg.artifact is chunks


async def test_obsidian_vault_search_02():
    """Obsidian vault をベクトル検索し、ToolMessage として結果を返せるか確認 (full_fetch=True).

    観点1: full_fetch=True のとき search_chunks() が top_k=9999 で呼ばれる
    """
    # 試験準備
    m_store = MagicMock(spec=ObsidianRetriever)
    m_store.search_chunks = AsyncMock(return_value=[])
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "obsidian_vault_search",
                "args": {"search_query": "アイデア", "filters": None, "full_fetch": True},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.obsidian_vault_search],
    )

    # 試験実施
    await agent.ainvoke(
        {"messages": [HumanMessage(content="全件取得して")]},
        context={"obsidian_retriever": m_store},
    )

    # 結果検証
    # 観点1: full_fetch=True のとき search_chunks() が top_k=9999 で呼ばれる
    m_store.search_chunks.assert_awaited_once_with("アイデア", top_k=9999, filters=None)


async def test_obsidian_vault_search_03():
    """Obsidian vault をベクトル検索し、ToolMessage として結果を返せるか確認 (filters 有り).

    観点1: search_chunks が dict 変換後の filters 付きで呼ばれる
    """
    # 試験準備
    chunks = [
        Document(
            id="doc-id-1",
            page_content="ノート本文",
            metadata={"document_id": "doc-id-1", "file_path": "notes/idea.md"},
        )
    ]
    m_store = MagicMock(spec=ObsidianRetriever)
    m_store.search_chunks = AsyncMock(return_value=chunks)

    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "obsidian_vault_search",
                "args": {
                    "search_query": "アイデア",
                    "filters": {"date": {"$gte": "2025-01-01 00:00:00"}},
                    "full_fetch": False,
                },
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.obsidian_vault_search],
    )

    # 試験実施
    await agent.ainvoke(
        {"messages": [HumanMessage(content="アイデアを検索して")]},
        context={"obsidian_retriever": m_store},
    )

    # 結果検証
    # 観点1: search_chunks が dict 変換後の filters 付きで呼ばれる
    m_store.search_chunks.assert_awaited_once_with(
        "アイデア", top_k=10, filters={"date": {"$gte": "2025-01-01 00:00:00"}}
    )


async def test_obsidian_vault_get_01():
    """Obsidian vault からノートを document_id で取得し、ToolMessage として結果を返せるか確認.

    観点1: get_documents_by_ids() に ids リストが渡される
    観点2:
        結果が ToolMessage として返り、content に path と page_content が含まれ、artifact が
        get_documents_by_ids() の返り値と一致する
    観点3: document_content_hash（DB内部管理用の値）は content に含まれない
    """
    # 試験準備
    docs = [
        Document(
            id="doc-id-2",
            page_content="取得したノート",
            metadata={
                "file_path": "folder/note.md",
                "document_content_hash": "internal-hash-should-not-leak",
            },
        )
    ]
    m_store = MagicMock(spec=ObsidianRetriever)
    m_store.get_documents_by_ids = AsyncMock(return_value=docs)

    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "obsidian_vault_get",
                "args": {"document_ids": ["sample_document_id"]},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.obsidian_vault_get],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="note.md を取得して")]},
        context={"obsidian_retriever": m_store},
    )

    # 結果検証
    # 観点1: get_documents_by_ids() に ids リストが渡される
    m_store.get_documents_by_ids.assert_awaited_once_with(["sample_document_id"])
    # 観点2: content に path と page_content が含まれ、artifact が返り値と一致する
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "title: note.md" in tool_msg.content
    assert "取得したノート" in tool_msg.content
    assert tool_msg.artifact is docs
    # 観点3: document_content_hash（DB内部管理用の値）は content に含まれない
    assert "internal-hash-should-not-leak" not in tool_msg.content


async def test_obsidian_vault_search_04():
    """検索に失敗した場合、エラー文字列だけが返ることを確認.

    観点1: ToolMessage.content が例外メッセージであること
    """
    # 試験準備
    m_store = MagicMock(spec=ObsidianRetriever)
    m_store.search_chunks = AsyncMock(side_effect=RuntimeError("検索できません"))
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "obsidian_vault_search",
                "args": {"search_query": "アイデア", "filters": None, "full_fetch": False},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.obsidian_vault_search],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="アイデアを検索して")]},
        context={"obsidian_retriever": m_store},
    )

    # 結果検証
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    # 観点1
    assert "検索できません" in tool_msg.content


async def test_obsidian_vault_get_02():
    """取得に失敗した場合、エラー文字列だけが返ることを確認.

    観点1: ToolMessage.content が例外メッセージであること
    """
    # 試験準備
    m_store = MagicMock(spec=ObsidianRetriever)
    m_store.get_documents_by_ids = AsyncMock(side_effect=RuntimeError("取得できません"))
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "obsidian_vault_get",
                "args": {"document_ids": ["sample_document_id"]},
                "id": "1",
                "type": "tool_call",
            }
        ],
    )
    agent = create_agent(
        model=fake_chat_model(ai_msg, "完了しました。"),
        tools=[tools.obsidian_vault_get],
    )

    # 試験実施
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="note.md を取得して")]},
        context={"obsidian_retriever": m_store},
    )

    # 結果検証
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    # 観点1
    assert "取得できません" in tool_msg.content
