import pytest
from langchain_core.documents import Document

from assistant_agent.entities.base import ObsidianFields, VaultUtils
from assistant_agent.loaders.obsidian import path_to_document_id
from assistant_agent.services import ObsidianRetriever
from assistant_agent.store import PostgresStoreConnector


@pytest.mark.integration
async def test_search_chunks_01(
    pg_conn: PostgresStoreConnector,
    pg_retriever_obs: ObsidianRetriever,
    pg_entity_obs: type[ObsidianFields],
    docs_obs: list[Document],
):
    """sync_chunks がチャンク metadata から forward_links を除外するか確認.

    観点1: forward_links を持つ doc にヒットする全チャンクの metadata に
        forward_links キーが含まれない
    """
    # 試験準備
    doc = next((d for d in docs_obs if d.metadata.get("forward_links")), None)
    if doc is None:
        pytest.fail("forward_links を持つ Document が docs_obs にない（テストデータ不備）")
    await VaultUtils.sync_docs(docs_obs, pg_conn.get_engine(), pg_entity_obs)
    await pg_retriever_obs.sync_chunks()

    # 試験実施
    results = await pg_retriever_obs.search_chunks(doc.page_content[:30], top_k=10, filters=None)
    target_chunks = [r for r in results if r.metadata.get("document_id") == doc.id]

    # 結果検証
    # 観点1
    assert len(target_chunks) >= 1
    for chunk in target_chunks:
        assert "forward_links" not in chunk.metadata


@pytest.mark.integration
async def test_get_backlinks_01(
    pg_conn: PostgresStoreConnector,
    pg_retriever_obs: ObsidianRetriever,
    pg_entity_obs: type[ObsidianFields],
    docs_obs: list[Document],
):
    """指定した document_id を参照する Document 一覧を取得できるか確認.

    document_content_hash は sync_docs 時に DB 側で算出される値のため、比較対象から除外する。

    観点1: リンク元のみ返り、リンク先は含まれない
    観点2: 返ってきた Document の id, page_content, metadata (document_content_hash 除く) が
        登録値と一致する
    観点3: 存在しない document_id を指定すると空リストが返る
    """
    # 試験準備
    doc_a = next(
        (d for d in docs_obs if d.metadata.get("forward_links")),
        None,
    )
    if doc_a is None:
        pytest.fail("forward_links を持つ Document が docs_obs にない（テストデータ不備）")
    link_tgt_id = doc_a.metadata["forward_links"][0]
    doc_b = next((d for d in docs_obs if d.id == link_tgt_id), None)
    if doc_b is None:
        pytest.fail("forward_links のリンク先が docs_obs にない（テストデータ不備）")
    await VaultUtils.sync_docs([doc_a, doc_b], pg_conn.get_engine(), pg_entity_obs)

    # 試験実施
    results = await pg_retriever_obs.get_backlinks(link_tgt_id)

    # 結果検証
    # 観点1
    assert len(results) == 1
    # 観点2
    assert results[0].id == doc_a.id
    assert results[0].page_content == doc_a.page_content
    result_metadata = {k: v for k, v in results[0].metadata.items() if k != "document_content_hash"}
    assert result_metadata == doc_a.metadata
    # 観点3: 存在しない document_id を指定すると空リストが返る
    assert await pg_retriever_obs.get_backlinks(path_to_document_id("nonexistent_target.md")) == []


@pytest.mark.integration
async def test_get_backlinks_02(pg_retriever_obs: ObsidianRetriever):
    """document_id が空文字列の場合にエラーとなるか確認.

    観点1: document_id が空文字列のとき ValueError を raise する
    """
    # 試験実施、結果検証
    # 観点1
    with pytest.raises(ValueError, match="document_id must not be empty"):
        await pg_retriever_obs.get_backlinks("")


@pytest.mark.integration
async def test_sync_chunks_01(
    pg_conn: PostgresStoreConnector,
    pg_retriever_obs: ObsidianRetriever,
    pg_entity_obs: type[ObsidianFields],
    docs_obs: list[Document],
):
    """sync_docs が raw テーブルへ forward_links を保持したまま格納するか確認.

    観点1: forward_links を持つ doc を sync_docs した後、get_documents_by_ids で
        返る raw 側 metadata に forward_links が保持される
    """
    # 試験準備
    raw_entity = pg_entity_obs
    doc = next((d for d in docs_obs if d.metadata.get("forward_links")), None)
    if doc is None:
        pytest.fail("forward_links を持つ Document が docs_obs にない（テストデータ不備）")
    await VaultUtils.sync_docs(docs_obs, pg_conn.get_engine(), raw_entity)

    # 試験実施
    assert doc.id is not None
    results = await pg_retriever_obs.get_documents_by_ids([doc.id])

    # 結果検証
    # 観点1
    assert len(results) == 1
    assert results[0].metadata["forward_links"] == doc.metadata["forward_links"]
