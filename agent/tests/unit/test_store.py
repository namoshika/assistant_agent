from unittest.mock import AsyncMock

import pytest
from langchain_core.embeddings import FakeEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from pytest_mock import MockerFixture
from sqlalchemy import Engine

from assistant_agent.entities.postgres import ObsidianChunkEntity, SampleChunkEntity
from assistant_agent.store import PostgresStoreConnector


class TestPostgresStoreConnector:
    def test_get_engine_01(self, mocker: MockerFixture) -> None:
        """get_engine が同期エンジンを返し、再利用すること.

        観点1: 接続文字列に対応した postgresql+psycopg の Engine が返ること
        観点2: 1回目と2回目の呼び出しが同一インスタンスを返すこと
        """
        # 試験準備
        mocker.patch.object(PGEngine, "from_connection_string")
        connector = PostgresStoreConnector("postgresql://u:p@host:5432/db")

        # 試験実施
        connector.connect()
        engine = connector.get_engine()

        # 結果検証
        assert isinstance(engine, Engine)
        assert engine.url.database == "db"
        assert engine.url.drivername == "postgresql+psycopg"
        assert connector.get_engine() is engine

    def test_get_vector_store_01(self, mocker: MockerFixture) -> None:
        """既存テーブルを同期検索用に開く際に、ベクトル検索のエンジンを再利用すること."""
        # 試験準備
        make_pg_engine = mocker.patch.object(PGEngine, "from_connection_string")
        create_store = mocker.patch.object(PGVectorStore, "create_sync")
        connector = PostgresStoreConnector("postgresql://u:p@host:5432/db")
        embedding = FakeEmbeddings(size=3)

        # 試験実施
        connector.connect()
        make_pg_engine.assert_called_once()
        create_store.assert_not_called()
        obsidian_store = connector.get_vector_store(ObsidianChunkEntity, embedding)
        sample_store = connector.get_vector_store(SampleChunkEntity, embedding)

        # 結果検証
        make_pg_engine.assert_called_once()
        url = make_pg_engine.call_args.args[0]
        assert url.drivername == "postgresql+asyncpg"
        assert url.database == "db"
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
        sync_engine = mocker.patch("assistant_agent.store.create_engine").return_value
        pg_engine = mocker.patch.object(PGEngine, "from_connection_string").return_value
        pg_engine.close = AsyncMock()
        connector = PostgresStoreConnector("postgresql://u:p@host:5432/db")

        # 試験実施
        with pytest.raises(RuntimeError, match="interrupted"):
            async with connector:
                connector.connect()
                raise RuntimeError("interrupted")

        # 結果検証
        sync_engine.dispose.assert_called_once_with()
        pg_engine.close.assert_awaited_once_with()

    def test_get_psycopg_pool_01(self, mocker: MockerFixture) -> None:
        """get_psycopg_pool が open=False の ConnectionPool を構築すること.

        観点1: 接続文字列が psycopg 互換の postgresql:// スキームへ変換されて渡ること
            （postgresql+psycopg:// 等の SQLAlchemy 用ドライバ指定は psycopg が解釈できないため）
        観点2: public スキーマを使わせないため search_path=app を options に指定すること
        観点3: チェックアウト時の生存確認として check コールバックを指定すること
        """
        mock_pool_cls = mocker.patch("assistant_agent.store.ConnectionPool")
        ctx = PostgresStoreConnector("postgresql+psycopg://u:p@host:5432/db")

        # 試験実施
        pool = ctx.get_psycopg_pool()

        # 結果検証
        # 観点1、観点2、観点3
        mock_pool_cls.assert_called_once_with(
            "postgresql://u:p@host:5432/db",
            connection_class=mocker.ANY,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": mocker.ANY,
                "options": "-c search_path=app",
            },
            check=mocker.ANY,
            open=False,
        )
        assert pool is mock_pool_cls.return_value
