from types import TracebackType
from typing import Self

from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine, PGVectorStore
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import DeclarativeBase

from assistant_agent.utils.absclass import StoreConnector


class PostgresStoreConnector(StoreConnector):
    """PostgreSQL バックエンドの StoreConnector 実装."""

    def __init__(self, connection_string: str) -> None:
        """Construct PostgresStoreConnector."""
        self._url = make_url(connection_string)
        self._engine: Engine | None = None
        self._pg_engine: PGEngine | None = None

    def connect(self) -> None:
        """利用開始前に同期 SQL 用とベクトル検索用のエンジンを作る."""
        if self._engine is not None:
            return
        engine = create_engine(self._url.set(drivername="postgresql+psycopg"))
        try:
            pg_engine = PGEngine.from_connection_string(
                self._url.set(drivername="postgresql+asyncpg")
            )
        except BaseException:
            engine.dispose()
            raise
        self._engine = engine
        self._pg_engine = pg_engine

    async def __aenter__(self) -> Self:
        """自身を返す."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """生成済みのベクトル検索用プールと SQLAlchemy エンジンを解放する."""
        engine, pg_engine = self._engine, self._pg_engine
        self._engine = self._pg_engine = None
        try:
            if pg_engine is not None:
                await pg_engine.close()
        finally:
            if engine is not None:
                engine.dispose()

    def get_engine(self) -> Engine:
        """検索・取り込み用の同期 SQLAlchemy エンジンを返す."""
        if self._engine is None:
            raise RuntimeError("先に connect() を呼び出してください。")
        return self._engine

    def get_vector_store(self, entity: type, embedding: Embeddings) -> PGVectorStore:
        """既存のチャンクテーブルを使う同期検索用ベクトルストアを返す."""
        if self._pg_engine is None:
            raise RuntimeError("先に connect() を呼び出してください。")
        assert issubclass(entity, DeclarativeBase)
        assert entity.metadata.schema is not None
        return PGVectorStore.create_sync(
            self._pg_engine,
            embedding,
            entity.__tablename__,
            entity.metadata.schema,
            # langchain_metadata は JSON 列として扱い、ほかのメタデータ列は自動検出する。
            ignore_metadata_columns=["langchain_metadata"],
        )

    def get_psycopg_pool(self) -> ConnectionPool[Connection[DictRow]]:
        """LangGraph checkpointer/store 用の psycopg ConnectionPool を返す（未オープン）."""
        psycopg_conn_string = self._url.set(drivername="postgresql")
        psycopg_conn_string = psycopg_conn_string.render_as_string(hide_password=False)
        return ConnectionPool(
            psycopg_conn_string,
            connection_class=Connection[DictRow],
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                # checkpoints 系テーブルを public スキーマへ作成させないため、
                # 接続の search_path を PSYCOPG_SCHEMA へ固定する。
                "options": "-c search_path=app",
            },
            # チェックアウト時に生存確認 (check) を行い、スリープ復帰後などで
            # サーバー側から切断済みのコネクションが再利用されるのを防ぐ。
            check=self._check_connection,
            open=False,
        )

    @staticmethod
    def _check_connection(conn: Connection[DictRow]) -> None:
        """接続が生きているかを確認する (psycopg_pool.check_connection 相当)."""
        # ライブラリ側の型定義が Connection[TupleRow] 固定になっており
        # Connection[DictRow] を渡すと Pyright エラーになるため、
        # 実装 (SELECT 1 相当の execute) をここに複製する。
        conn.execute("")
