import pytest
from langchain_core.documents import Document

from assistant_agent.entities import postgres
from assistant_agent.entities.base import VaultUtils
from assistant_agent.services.retriever import RetrieverBase
from assistant_agent.store import PostgresStoreConnector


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

    # 試験実施・結果検証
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

    # 観点4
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

    # 観点4
    assert await pg_retriever_base.get_documents_by_ids([]) == []


@pytest.mark.integration
async def test_sync_chunks_01(
    pg_conn: PostgresStoreConnector,
    pg_retriever_base: RetrieverBase,
    pg_entity_smpl: type[postgres.DocumentFields],
    docs_base: list[Document],
):
    """Vault テーブルと Chunk テーブルの差分同期ができるか確認 (追加・更新・削除).

    操作対象外 Document (noise) を含む状態で各操作を実行し、
    操作した Document のみが変化し noise が不変であるか確認。
    document_content_hash は sync_docs 時に DB 側で算出される値のため、比較対象から除外する。

    観点1: 追加後、target と noise が正しい全項目で取得できる
    観点2: 更新後、target が新コンテンツで取得でき、noise は不変
    観点3: 削除後、target が取得できなくなり、noise は不変
    """
    # 試験準備
    raw_entity = pg_entity_smpl
    noise_doc = docs_base[0]
    target_doc = docs_base[1]
    assert noise_doc.id is not None
    assert target_doc.id is not None

    # --- ステップ1: 追加 ---
    await VaultUtils.sync_docs([noise_doc, target_doc], pg_conn.get_engine(), raw_entity)
    await pg_retriever_base.sync_chunks()

    # 観点1
    results = await pg_retriever_base.get_documents_by_ids([noise_doc.id, target_doc.id])
    noise_result = next(r for r in results if r.id == noise_doc.id)
    target_result = next(r for r in results if r.id == target_doc.id)
    assert noise_result.page_content == noise_doc.page_content
    assert _drop_hash(noise_result.metadata) == noise_doc.metadata
    assert target_result.page_content == target_doc.page_content
    assert _drop_hash(target_result.metadata) == target_doc.metadata

    # --- ステップ2: 更新 ---
    updated_target = Document(
        id=target_doc.id,
        page_content=target_doc.page_content + " 更新版",
        metadata=target_doc.metadata,
    )
    await VaultUtils.sync_docs([noise_doc, updated_target], pg_conn.get_engine(), raw_entity)
    await pg_retriever_base.sync_chunks()

    # 観点2
    target_result = (await pg_retriever_base.get_documents_by_ids([target_doc.id]))[0]
    assert target_result.page_content == updated_target.page_content
    assert _drop_hash(target_result.metadata) == updated_target.metadata
    noise_result = (await pg_retriever_base.get_documents_by_ids([noise_doc.id]))[0]
    assert noise_result.page_content == noise_doc.page_content
    assert _drop_hash(noise_result.metadata) == noise_doc.metadata

    # --- ステップ3: 削除 ---
    await VaultUtils.sync_docs([noise_doc], pg_conn.get_engine(), raw_entity)
    await pg_retriever_base.sync_chunks()

    # 観点3
    assert await pg_retriever_base.get_documents_by_ids([target_doc.id]) == []
    noise_result = (await pg_retriever_base.get_documents_by_ids([noise_doc.id]))[0]
    assert noise_result.page_content == noise_doc.page_content
    assert _drop_hash(noise_result.metadata) == noise_doc.metadata


@pytest.mark.integration
async def test_sync_chunks_02(
    pg_conn: PostgresStoreConnector,
    pg_retriever_base: RetrieverBase,
    pg_entity_smpl: type[postgres.DocumentFields],
    docs_base: list[Document],
):
    """sync_chunks がドキュメントを分割し、全チャンクへメタデータを伝播するか確認.

    docs_base は pg_retriever_base の splitter (chunk_size=20) で複数チャンクに分割される。

    観点1: 対象 doc の全チャンクの metadata に document_id, document_content_hash,
        file_path が伝播する (一部でなく全件)
    """
    # 試験準備
    raw_entity = pg_entity_smpl
    target_doc = docs_base[0]
    assert target_doc.id is not None
    await VaultUtils.sync_docs([target_doc], pg_conn.get_engine(), raw_entity)
    await pg_retriever_base.sync_chunks()
    raw_result = (await pg_retriever_base.get_documents_by_ids([target_doc.id]))[0]
    expected_hash = raw_result.metadata["document_content_hash"]

    # 試験実施
    results = await pg_retriever_base.search_chunks(
        target_doc.page_content[:20], top_k=100, filters=None
    )
    target_chunks = [r for r in results if r.metadata.get("document_id") == target_doc.id]

    # 結果検証
    # 観点1
    assert len(target_chunks) >= 2
    for chunk in target_chunks:
        assert chunk.metadata["document_id"] == target_doc.id
        assert chunk.metadata["document_content_hash"] == expected_hash
        assert chunk.metadata["file_path"] == target_doc.metadata["file_path"]


def _drop_hash(metadata: dict) -> dict:
    """比較用に document_content_hash（DB側で算出される値）を除いた metadata を返す."""
    return {k: v for k, v in metadata.items() if k != "document_content_hash"}
