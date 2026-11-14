import uuid
from collections.abc import Sequence

import mlflow
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_text_splitters import TextSplitter
from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import DeclarativeBase

from assistant_agent.entities import base
from assistant_agent.utils.absclass import StoreConnector


class RetrieverBase:
    """Vault レトリーバーの共通基底クラス."""

    def __init__(
        self,
        store_conn: StoreConnector,
        vault_entity: type[base.DocumentFields],
        chunk_entity: type[base.ChunkFields],
        splitter: TextSplitter,
        embed_model: Embeddings,
        chunk_excluded_metadata_keys: set[str],
    ):
        """Construct RetrieverBase.

        Args:
            store_conn: ベクターストアを生成するファクトリ。
            vault_entity: Vault テーブルに対応する ORM エンティティクラス。
            chunk_entity: チャンクテーブルに対応する ORM エンティティクラス。
            splitter: チャンク分割器。
            embed_model: テキスト埋め込みモデル。
            chunk_excluded_metadata_keys: sync_chunks でチャンク Document を生成する際、
                document_metadata から除外するキー。派生クラス固有のメタデータ
                （例: Obsidian の forward_links）をチャンク側に持たせたくない場合に使う。
                除外不要なら空集合を渡す。

        """
        self._store_conn = store_conn
        self._vault_entity = vault_entity
        self._chunk_entity = chunk_entity
        self._splitter = splitter
        self._embed_model = embed_model
        self._chunk_excluded_metadata_keys = chunk_excluded_metadata_keys
        self._initialized: bool = False

    _sa_engine: AsyncEngine

    async def initialize(self) -> None:
        """ストアを遅延初期化する。2回目以降の呼び出しはスキップ.

        派生クラスでオーバーライドする場合は super().initialize() を呼び出すこと。
        """
        if self._initialized:
            return

        assert issubclass(self._chunk_entity, DeclarativeBase)
        assert self._chunk_entity.metadata.schema is not None
        self._sa_engine = self._store_conn.get_engine()
        self._vector_store = await PGVectorStore.create(
            PGEngine.from_engine(self._sa_engine),
            self._embed_model,
            self._chunk_entity.__tablename__,
            self._chunk_entity.metadata.schema,
            # 空リストは falsy 判定されるため、metadata_columns 自動認識を確実に発動させる目的で
            # metadata_json_column（JSON 列としての扱いは変わらない）を明示的に指定する
            ignore_metadata_columns=["langchain_metadata"],
        )
        self._initialized = True

    @mlflow.trace(span_type="RETRIEVER")
    async def search_chunks(
        self, query: str, top_k: int, filters: dict | None
    ) -> Sequence[Document]:
        """チャンク類似検索結果をそのまま返す.

        返却する Document はチャンク（page_content 付き）であり、document_id の重複除去は
        行わない。metadata["document_id"] を手がかりに、必要なら get_documents_by_ids で
        元ドキュメント全文を取得できる。
        """
        await self.initialize()
        return await self._vector_store.asimilarity_search(query, k=top_k, filter=filters)

    @mlflow.trace(span_type="RETRIEVER")
    async def get_documents_by_ids(self, document_ids: Sequence[str]) -> Sequence[Document]:
        """document_id の完全一致する Document を取得する."""
        await self.initialize()
        async with AsyncSession(self._sa_engine) as session:
            rows = (
                await session.scalars(
                    select(self._vault_entity).where(
                        self._vault_entity.document_id.in_(document_ids)
                    )
                )
            ).all()

        id_to_doc = {
            row.document_id: Document(
                id=row.document_id,
                page_content=row.content,
                metadata={
                    "document_content_hash": row.document_content_hash,
                    "file_path": row.file_path,
                    **(row.document_metadata or {}),
                },
            )
            for row in rows
        }
        return [id_to_doc[doc_id] for doc_id in document_ids if doc_id in id_to_doc]

    async def sync_chunks(self) -> None:
        """差分を同期する。doc と chunk の照合には (document_id, document_content_hash) を使う."""
        await self.initialize()
        doc_entity = self._vault_entity
        chk_entity = self._chunk_entity

        # 同じ (document_id, document_content_hash) の chunk がない doc を分割・埋め込みする。
        matching_chunk = (
            select(chk_entity.document_id)
            .where(
                chk_entity.document_id == doc_entity.document_id,
                chk_entity.document_content_hash == doc_entity.document_content_hash,
            )
            .correlate(doc_entity)
        )
        # 同じ (document_id, document_content_hash) の doc がない chunk を削除する。
        matching_doc = (
            select(doc_entity.document_id)
            .where(
                doc_entity.document_id == chk_entity.document_id,
                doc_entity.document_content_hash == chk_entity.document_content_hash,
            )
            .correlate(chk_entity)
        )

        async with self._sa_engine.begin() as conn:
            changed_docs = await conn.execute(select(doc_entity).where(~matching_chunk.exists()))
            new_chunks = []
            for row in changed_docs:
                metadata = {
                    key: value
                    for key, value in (row.document_metadata or {}).items()
                    if key not in self._chunk_excluded_metadata_keys
                    and key not in {"document_id", "document_content_hash"}
                } | {"file_path": row.file_path}
                new_chunks.extend(
                    {
                        "langchain_id": uuid.uuid4(),
                        "document_id": row.document_id,
                        "document_content_hash": row.document_content_hash,
                        "content": content,
                        "langchain_metadata": metadata,
                    }
                    for content in self._splitter.split_text(row.content)
                )

            await conn.execute(delete(chk_entity).where(~matching_doc.exists()))
            if new_chunks:
                embeddings = await self._embed_model.aembed_documents(
                    [chunk["content"] for chunk in new_chunks]
                )
                await conn.execute(
                    insert(chk_entity),
                    [
                        {**chunk, "embedding": embedding}
                        for chunk, embedding in zip(new_chunks, embeddings, strict=True)
                    ],
                )
