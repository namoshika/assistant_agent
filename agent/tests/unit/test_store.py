import pytest
from langchain_core.embeddings import FakeEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from pytest_mock import MockerFixture
from sqlalchemy.ext.asyncio import AsyncEngine

from assistant_agent.entities.postgres import ObsidianChunkEntity, SampleChunkEntity
from assistant_agent.store import PostgresStoreConnector


class TestPostgresStoreConnector:
    def test_connect_01(self, mocker: MockerFixture) -> None:
        """PostgresStoreConnector.connect が切断検知付きのエンジンを共有すること.

        観点1: pool_pre_ping=True の非同期エンジンを生成すること
        観点2: ベクトル検索がそのエンジンを共有すること
        """
        # 試験準備
        create_engine = mocker.patch("assistant_agent.store.create_async_engine")
        make_pg_engine = mocker.patch.object(PGEngine, "from_engine")
        connector = PostgresStoreConnector("postgresql://u:p@host:5432/db")

        # 試験実施
        connector.connect()

        # 結果検証
        # 観点1
        assert create_engine.call_args.kwargs["pool_pre_ping"] is True
        # 観点2
        make_pg_engine.assert_called_once_with(create_engine.return_value)

    def test_get_engine_01(self) -> None:
        """get_engine が非同期エンジンを返し、再利用すること.

        観点1: 接続文字列に対応した postgresql+psycopg の AsyncEngine が返ること
        観点2: 1回目と2回目の呼び出しが同一インスタンスを返すこと
        """
        # 試験準備
        connector = PostgresStoreConnector("postgresql://u:p@host:5432/db")

        # 試験実施
        connector.connect()
        engine = connector.get_engine()

        # 結果検証
        assert isinstance(engine, AsyncEngine)
        assert engine.url.database == "db"
        assert engine.url.drivername == "postgresql+psycopg"
        assert connector.get_engine() is engine

    async def test_get_vector_store_01(self, mocker: MockerFixture) -> None:
        """既存テーブルを開く際に、ベクトル検索のエンジンを再利用すること."""
        # 試験準備
        make_pg_engine = mocker.patch.object(PGEngine, "from_engine")
        create_store = mocker.patch.object(PGVectorStore, "create")
        connector = PostgresStoreConnector("postgresql://u:p@host:5432/db")
        embedding = FakeEmbeddings(size=3)

        # 試験実施
        connector.connect()
        make_pg_engine.assert_called_once()
        create_store.assert_not_called()
        obsidian_store = await connector.get_vector_store(ObsidianChunkEntity, embedding)
        sample_store = await connector.get_vector_store(SampleChunkEntity, embedding)

        # 結果検証
        make_pg_engine.assert_called_once()
        pg_engine = make_pg_engine.return_value
        assert create_store.call_args_list == [
            mocker.call(
                pg_engine,
                embedding,
                entity.__tablename__,
                entity.metadata.schema,
                ignore_metadata_columns=["langchain_metadata"],
            )
            for entity in (ObsidianChunkEntity, SampleChunkEntity)
        ]
        assert obsidian_store is sample_store is create_store.return_value

    async def test_context_manager_01(self, mocker: MockerFixture) -> None:
        """コンテキストを抜けると、connect() で生成したエンジンが例外発生時にも解放されること."""
        # 試験準備
        engine = mocker.patch("assistant_agent.store.create_async_engine").return_value
        engine.dispose = mocker.AsyncMock()
        mocker.patch.object(PGEngine, "from_engine")
        connector = PostgresStoreConnector("postgresql://u:p@host:5432/db")

        # 試験実施
        with pytest.raises(RuntimeError, match="interrupted"):
            async with connector:
                connector.connect()
                raise RuntimeError("interrupted")

        # 結果検証
        engine.dispose.assert_awaited_once_with()
