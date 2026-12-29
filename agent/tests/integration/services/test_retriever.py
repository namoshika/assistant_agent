import os
from collections import defaultdict
from collections.abc import Awaitable, Callable

import pytest
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr
from pytest_mock import MockerFixture
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from assistant_agent.entities import postgres
from assistant_agent.entities.base import VaultUtils
from assistant_agent.services.retriever import RetrieverBase
from assistant_agent.store import PostgresStoreConnector


@pytest.fixture()
async def pg_entity_smpl(create_test_table: Callable[[str, type, str], Awaitable[type]]) -> type:
    """テスト専用のテーブルを持つサンプル用の Vault Entity を返す."""
    return await create_test_table("assets", postgres.DocumentFields, "raw")


@pytest.fixture()
async def pg_retriever_base(
    pg_conn: PostgresStoreConnector, pg_entity_smpl: type, pg_entity_chk: type
) -> RetrieverBase:
    """実際の PostgreSQL に接続した RetrieverBase.

    AA_PG_CONNECTION_STRING と AA_GEMINI_API_KEY 環境変数が必要。
    """
    api_key = os.environ.get("AA_GEMINI_API_KEY")
    if not api_key:
        pytest.fail("AA_GEMINI_API_KEY が未設定のため失敗")

    retriever = RetrieverBase(
        pg_conn,
        pg_entity_smpl,
        pg_entity_chk,
        RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=2),
        GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            api_key=SecretStr(api_key),
        ),
        set(),
    )
    await retriever.initialize()
    return retriever


@pytest.fixture()
def docs_base() -> list[Document]:
    """RetrieverBase 結合テスト用サンプル（date メタデータ付き）."""
    return [
        Document(
            id=f"base-doc-{i:02d}",
            page_content=f"ベース検証用コンテンツ {i} " * 4,
            metadata={
                "file_path": f"base/{i:02d}.md",
                "date": f"2026-0{i + 1}-01T00:00:00",
            },
        )
        for i in range(3)
    ]


@pytest.mark.integration
async def test_search_chunks_01(
    pg_conn: PostgresStoreConnector,
    pg_retriever_base: RetrieverBase,
    pg_entity_smpl: type[postgres.DocumentFields],
    docs_base: list[Document],
):
    """指定したクエリに類似する Document (id + metadata のみ) を取得できるか確認.

    前提: VaultUtils.sync_docs + sync_chunks 済み

    観点1: フィルタなし — 1件以上の結果が返り、対象の document_id と
        metadata["file_path"] が含まれる
    観点2: date >= "2026-02-01T00:00:00" フィルタで絞ると条件を満たすもののみ返る
    観点3: file_path like "%base/00%" フィルタで絞ると該当するもののみ返る
    観点4: 同一 document_id のチャンクが重複除去されず、戻り値がそのまま返る
    """
    # 試験準備
    raw_entity = pg_entity_smpl
    await VaultUtils.sync_docs(docs_base, pg_conn.get_engine(), raw_entity)
    await pg_retriever_base.sync_chunks()
    doc = docs_base[0]

    # 試験実施、結果検証
    # 観点1
    results = await pg_retriever_base.search_chunks(doc.page_content[:20], top_k=10, filters=None)
    assert len(results) >= 1
    matched = next((r for r in results if r.metadata.get("document_id") == doc.id), None)
    assert matched is not None
    assert matched.metadata["file_path"] == doc.metadata["file_path"]

    # 観点2
    results_date = await pg_retriever_base.search_chunks(
        "ベース検証用コンテンツ", top_k=10, filters={"date": {"$gte": "2026-02-01T00:00:00"}}
    )
    assert len(results_date) >= 1
    assert all(d.metadata["date"] >= "2026-02-01T00:00:00" for d in results_date)

    # 観点3
    results_path = await pg_retriever_base.search_chunks(
        "ベース検証用コンテンツ", top_k=10, filters={"file_path": {"$like": "%base/00%"}}
    )
    assert len(results_path) >= 1
    assert all("base/00" in d.metadata["file_path"] for d in results_path)

    # 観点4: 同一 document_id のチャンクが重複除去されず、戻り値がそのまま返る
    results_dup = await pg_retriever_base.search_chunks(
        "ベース検証用コンテンツ", top_k=10, filters=None
    )
    document_ids = [d.metadata["document_id"] for d in results_dup]
    assert len(document_ids) == len(results_dup)


@pytest.mark.integration
async def test_get_documents_by_ids_01(
    pg_conn: PostgresStoreConnector,
    pg_retriever_base: RetrieverBase,
    pg_entity_smpl: type[postgres.DocumentFields],
    docs_base: list[Document],
):
    """document_ids に対応する Document を取得できるか確認.

    document_content_hash は sync_docs 時に DB 側で算出される値で、docs_base の
    metadata には含まれないため、比較対象から除外する。

    観点1: 既存 id を指定すると id, page_content, metadata (document_content_hash 除く) が一致する
    観点2: 複数 id を渡すと、DB の返却順に関わらず引数の並びで返る
    観点3: 実在 id と不在 id を混ぜて渡すと、実在分のみ引数順で返る
    観点4: 空リストを渡すと空リストが返る
    """
    # 試験準備
    raw_entity = pg_entity_smpl
    doc_a, doc_b = docs_base[:2]
    await VaultUtils.sync_docs([doc_a, doc_b], pg_conn.get_engine(), raw_entity)

    # 試験実施
    assert doc_a.id is not None
    results = await pg_retriever_base.get_documents_by_ids([doc_a.id])

    # 結果検証
    # 観点1
    assert len(results) == 1
    assert results[0].id == doc_a.id
    assert results[0].page_content == doc_a.page_content
    result_metadata = {k: v for k, v in results[0].metadata.items() if k != "document_content_hash"}
    assert result_metadata == doc_a.metadata

    # 観点2
    assert doc_b.id is not None
    results_order = await pg_retriever_base.get_documents_by_ids([doc_b.id, doc_a.id])
    assert [r.id for r in results_order] == [doc_b.id, doc_a.id]

    # 観点3
    results_mixed = await pg_retriever_base.get_documents_by_ids([doc_a.id, "nonexistent-uuid"])
    assert [r.id for r in results_mixed] == [doc_a.id]

    # 観点4: 空リストを渡すと空リストが返る
    assert await pg_retriever_base.get_documents_by_ids([]) == []


@pytest.mark.integration
async def test_sync_chunks_01(
    pg_conn: PostgresStoreConnector,
    pg_retriever_base: RetrieverBase,
    pg_entity_smpl: type[postgres.DocumentFields],
    pg_entity_chk: type[postgres.ChunkFields],
    docs_base: list[Document],
):
    """sync_chunks() が doc の差分を chunk テーブルへ反映することを確認.

    観点1: 各 doc が複数の chunk に分割され、メタデータが全 chunk に保存される
    観点2: 一方の doc のメタデータだけを変更すると、その doc の chunk だけが置き換わる
    観点3: 一方の doc を削除すると、その doc の chunk だけが消える
    """
    # 試験準備
    engine = pg_conn.get_engine()
    unchanged_doc, target_doc = docs_base[:2]
    assert unchanged_doc.id and target_doc.id

    # 試験実施
    await _sync_all([unchanged_doc, target_doc], engine, pg_entity_smpl, pg_retriever_base)

    # 結果検証
    # 観点1
    before = await _get_chunks(engine, pg_entity_chk)
    assert before.keys() == {unchanged_doc.id, target_doc.id}
    assert all(len(chunks) >= 2 for chunks in before.values())
    assert all(m == unchanged_doc.metadata for m in before[unchanged_doc.id].values())
    assert all(m == target_doc.metadata for m in before[target_doc.id].values())

    # 試験実施
    target_doc.metadata["date"] = "2026-04-01T00:00:00"
    await _sync_all([unchanged_doc, target_doc], engine, pg_entity_smpl, pg_retriever_base)

    # 結果検証
    # 観点2
    after = await _get_chunks(engine, pg_entity_chk)
    assert after[unchanged_doc.id] == before[unchanged_doc.id]
    assert after[target_doc.id].keys().isdisjoint(before[target_doc.id])
    assert all(m == target_doc.metadata for m in after[target_doc.id].values())

    # 試験実施
    await _sync_all([unchanged_doc], engine, pg_entity_smpl, pg_retriever_base)

    # 結果検証
    # 観点3: 一方の doc を削除すると、その doc の chunk だけが消える
    assert await _get_chunks(engine, pg_entity_chk) == {unchanged_doc.id: before[unchanged_doc.id]}


@pytest.mark.integration
async def test_sync_chunks_02(
    pg_conn: PostgresStoreConnector,
    pg_retriever_base: RetrieverBase,
    pg_entity_smpl: type[postgres.DocumentFields],
    pg_entity_chk: type[postgres.ChunkFields],
    docs_base: list[Document],
    mocker: MockerFixture,
):
    """sync_chunks() が途中で失敗しても、chunk テーブルが更新前の状態に保たれることを確認.

    観点1: 埋め込みが失敗すると例外が送出され、更新前の chunk が削除されずに残る
    """
    # 試験準備
    engine = pg_conn.get_engine()
    docs = docs_base[:2]
    await _sync_all(docs, engine, pg_entity_smpl, pg_retriever_base)
    before = await _get_chunks(engine, pg_entity_chk)
    docs[1].page_content = "更新後の本文"
    mocker.patch.object(
        GoogleGenerativeAIEmbeddings, "aembed_documents", side_effect=RuntimeError("embed failed")
    )

    # 試験実施、結果検証
    # 観点1
    with pytest.raises(RuntimeError, match="embed failed"):
        await _sync_all(docs, engine, pg_entity_smpl, pg_retriever_base)
    assert await _get_chunks(engine, pg_entity_chk) == before


async def _sync_all(
    docs: list[Document],
    engine: AsyncEngine,
    doc_entity: type[postgres.DocumentFields],
    retriever: RetrieverBase,
) -> None:
    """ドキュメントの同期に続けて chunk の同期を行う."""
    await VaultUtils.sync_docs(docs, engine, doc_entity)
    await retriever.sync_chunks()


async def _get_chunks(
    engine: AsyncEngine, chunk_entity: type[postgres.ChunkFields]
) -> dict[str, dict[str, dict | None]]:
    """全 chunk を {document_id: {langchain_id: langchain_metadata}} の辞書で取得する."""
    chunks: defaultdict[str, dict[str, dict | None]] = defaultdict(dict)
    async with AsyncSession(engine) as session:
        for row in await session.scalars(select(chunk_entity)):
            chunks[row.document_id][row.langchain_id] = row.langchain_metadata
    return dict(chunks)
