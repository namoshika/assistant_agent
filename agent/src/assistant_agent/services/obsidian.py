import os
from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from assistant_agent.entities import base
from assistant_agent.entities import postgres as entities
from assistant_agent.services.retriever import RetrieverBase
from assistant_agent.utils.absclass import StoreConnector
from assistant_agent.utils.context import ContextRegistry


class ObsidianRetriever(RetrieverBase):
    """Obsidian Vault レトリーバー."""

    _vault_entity: type[base.ObsidianFields]

    def __init__(
        self,
        store_conn: StoreConnector,
        vault_entity: type[base.ObsidianFields],
        chunk_entity: type[base.ChunkFields],
        splitter: TextSplitter,
        embed_model: Embeddings,
    ) -> None:
        """forward_links をチャンクのメタデータから除外する設定で初期化する."""
        super().__init__(
            store_conn=store_conn,
            vault_entity=vault_entity,
            chunk_entity=chunk_entity,
            splitter=splitter,
            embed_model=embed_model,
            chunk_excluded_metadata_keys={"forward_links"},
        )

    async def get_backlinks(self, document_id: str) -> Sequence[Document]:
        """document_id のノートにリンクしているノートを返す（バックリンク）.

        doc_metadata["forward_links"] は document_id のリストを格納している前提。
        document_id が空文字列の場合は ValueError を raise する。
        """
        await self.initialize()
        if not document_id:
            raise ValueError("document_id must not be empty")
        async with AsyncSession(self._sa_engine) as session:
            rows = (
                await session.scalars(
                    select(self._vault_entity).where(
                        self._vault_entity.backlink_filter(document_id)
                    )
                )
            ).all()
        return [
            Document(
                id=row.document_id,
                page_content=row.content,
                metadata={
                    "document_content_hash": row.document_content_hash,
                    "file_path": row.file_path,
                    **(row.document_metadata or {}),
                },
            )
            for row in rows
        ]


@ContextRegistry.register("obsidian_retriever")
def build(store_conn: StoreConnector | None = None, **_: Any) -> ObsidianRetriever | None:
    """Obsidian レトリーバーを生成する (chunk_size=1024)."""
    if store_conn is None:
        return None
    api_key = os.getenv("AA_GEMINI_API_KEY")
    assert api_key is not None

    return ObsidianRetriever(
        store_conn,
        entities.ObsidianEntity,
        entities.ObsidianChunkEntity,
        RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=200),
        GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            api_key=SecretStr(api_key),
        ),
    )


@ContextRegistry.register("obsidian_retriever", variant="chunk_512")
def build_c512(store_conn: StoreConnector | None = None, **_: Any) -> ObsidianRetriever | None:
    """Obsidian レトリーバーを生成する (chunk_size=512)."""
    if store_conn is None:
        return None
    api_key = os.getenv("AA_GEMINI_API_KEY")
    assert api_key is not None

    return ObsidianRetriever(
        store_conn,
        entities.ObsidianEntity,
        entities.ObsidianChunkEntity,
        RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=80),
        GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            api_key=SecretStr(api_key),
        ),
    )
