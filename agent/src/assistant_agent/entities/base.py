import hashlib
from abc import abstractmethod
from datetime import datetime

from langchain_core.documents import Document
from sqlalchemy import JSON, DateTime, Integer, String, Text, delete, insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql.elements import ColumnElement


class DocumentFields:
    """ドキュメントテーブルの共通カラム."""

    document_id: Mapped[str] = mapped_column(String, primary_key=True, sort_order=0)
    document_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=False, sort_order=1)
    document_content_hash: Mapped[str] = mapped_column(String, nullable=False, sort_order=2)
    content: Mapped[str] = mapped_column(String, nullable=False, sort_order=3)
    file_path: Mapped[str] = mapped_column(String, nullable=False, unique=True, sort_order=4)


class ChunkFields:
    """チャンクテーブルの共通カラム（postgres 固有型は派生クラスでオーバーライドする）."""

    langchain_id: Mapped[str] = mapped_column(String, primary_key=True, sort_order=0)
    langchain_metadata: Mapped[dict | None] = mapped_column(JSON, sort_order=1)
    document_id: Mapped[str] = mapped_column(String, nullable=False, sort_order=2)
    document_content_hash: Mapped[str] = mapped_column(String, nullable=False, sort_order=3)
    content: Mapped[str] = mapped_column(String, nullable=False, sort_order=4)
    embedding: Mapped[list[float]] = mapped_column(String, nullable=False, sort_order=5)


class DispatchFields:
    """DispatcherService が扱う予定（Dispatch）の共通カラム定義."""

    dispatch_id: Mapped[str] = mapped_column(Text, primary_key=True)
    agent_id: Mapped[str] = mapped_column(Text, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    interval_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ObsidianFields(DocumentFields):
    @classmethod
    @abstractmethod
    def backlink_filter(cls, document_id: str) -> ColumnElement[bool]:
        """forward_links に document_id を含む行を絞り込む WHERE 句を返す."""
        raise NotImplementedError


class VaultUtils:
    """ドキュメントを DB に同期するクラス."""

    @staticmethod
    async def sync_docs(
        documents: list[Document],
        sa_engine: AsyncEngine,
        raw_entity: type[DocumentFields],
    ) -> None:
        """テーブルを引数 documents の内容で洗い替えする."""
        rows = [
            {
                "document_id": doc.id,
                "document_metadata": {
                    key: doc.metadata[key]
                    for key in doc.metadata
                    if key not in ("file_path", "document_content_hash")
                },
                "document_content_hash": hashlib.sha256(doc.page_content.encode()).hexdigest(),
                "content": doc.page_content,
                "file_path": doc.metadata["file_path"],
            }
            for doc in documents
        ]
        assert rows is not None
        async with AsyncSession(sa_engine) as session:
            await session.execute(delete(raw_entity))
            await session.execute(insert(raw_entity), rows)
            await session.commit()
