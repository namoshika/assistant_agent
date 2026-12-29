from types import TracebackType
from typing import Self

from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine, PGVectorStore
from sqlalchemy.engine.url import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from assistant_agent.utils.absclass import StoreConnector


class PostgresStoreConnector(StoreConnector):
    """PostgreSQL バックエンドの StoreConnector 実装."""

    def __init__(self, connection_string: str) -> None:
        """Construct PostgresStoreConnector."""
        self._url = make_url(connection_string).set(drivername="postgresql+psycopg")
        self._engine: AsyncEngine | None = None
        self._pg_engine: PGEngine | None = None

    def connect(self) -> None:
        """利用開始前に、SQL とベクトル検索で共有するエンジンを作る."""
        if self._engine is not None:
            return
        self._engine = create_async_engine(self._url, pool_pre_ping=True)
        self._pg_engine = PGEngine.from_engine(self._engine)

    async def __aenter__(self) -> Self:
        """自身を返す."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """生成済みのエンジンを解放する."""
        engine = self._engine
        self._engine = self._pg_engine = None
        if engine is not None:
            await engine.dispose()

    def get_engine(self) -> AsyncEngine:
        """SQL 用の非同期 SQLAlchemy エンジンを返す."""
        if self._engine is None:
            raise RuntimeError("先に connect() を呼び出してください。")
        return self._engine

    async def get_vector_store(self, entity: type, embedding: Embeddings) -> PGVectorStore:
        """既存のチャンクテーブルを使うベクトルストアを返す."""
        if self._pg_engine is None:
            raise RuntimeError("先に connect() を呼び出してください。")
        assert issubclass(entity, DeclarativeBase)
        assert entity.metadata.schema is not None
        return await PGVectorStore.create(
            self._pg_engine,
            embedding,
            entity.__tablename__,
            entity.metadata.schema,
            # langchain_metadata は JSON 列として扱い、ほかのメタデータ列は自動検出する。
            ignore_metadata_columns=["langchain_metadata"],
        )
