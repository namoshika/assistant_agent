import uuid

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, empty_checkpoint
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from assistant_agent.entities.checkpoint import CheckpointEntity
from assistant_agent.store import PostgresStoreConnector


@pytest.fixture
def thread_id() -> str:
    """テストごとに一意な thread_id."""
    return f"test-checkpoint-entity:{uuid.uuid4().hex[:8]}"


class TestPostgresStoreConnector:
    @pytest.mark.integration
    def test_get_engine_01(self, pg_conn: PostgresStoreConnector) -> None:
        """get_engine が Engine（同期）を返すこと.

        観点1: Engine インスタンスが返ること
        観点2: 同一インスタンスが返ること（キャッシュ）
        観点3: SELECT 1 で PostgreSQL と通信できること
        """
        # 試験実施
        engine = pg_conn.get_engine()

        # 結果検証
        # 観点1
        assert engine is not None
        # 観点2
        assert pg_conn.get_engine() is engine
        # 観点3
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1")).scalar()
        assert result == 1

    @pytest.mark.integration
    def test_get_psycopg_pool_01(self, pg_conn: PostgresStoreConnector) -> None:
        """get_psycopg_pool が実際に PostgreSQL へオープンできること.

        観点1: SELECT 1 で PostgreSQL と通信できること
        """
        # 試験実施
        with pg_conn.get_psycopg_pool() as pool, pool.connection() as conn:
            cursor = conn.execute("SELECT 1")
            result = cursor.fetchone()

        # 結果検証
        # 観点1
        assert result == {"?column?": 1}

    @pytest.mark.integration
    def test_get_psycopg_pool_02(self, pg_conn: PostgresStoreConnector, thread_id: str) -> None:
        """get_psycopg_pool の接続で PostgresSaver が書き込んだ checkpoint を CheckpointEntity 経由の SELECT で読み出せること.

        観点1: 書き込んだ thread_id・checkpoint_id が SELECT 結果に含まれること
        """  # noqa: E501
        checkpoint: Checkpoint = empty_checkpoint()
        config: RunnableConfig = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}

        # 試験実施
        with pg_conn.get_psycopg_pool() as pool:
            saver = PostgresSaver(conn=pool)
            saver.setup()
            try:
                saver.put(config, checkpoint, {}, {})

                # 結果検証
                # 観点1
                with Session(pg_conn.get_engine()) as session:
                    rows = (
                        session.scalars(
                            select(CheckpointEntity).where(CheckpointEntity.thread_id == thread_id)
                        )
                    ).all()
            finally:
                saver.delete_thread(thread_id)
        assert len(rows) == 1
        assert rows[0].thread_id == thread_id
        assert rows[0].checkpoint_id == checkpoint["id"]

    @pytest.mark.integration
    async def test_get_psycopg_pool_03(
        self, pg_conn: PostgresStoreConnector, thread_id: str
    ) -> None:
        """非同期版で保存した会話を、同期版の PostgresSaver で復元できること."""
        # 試験準備
        url = pg_conn.get_engine().url.set(drivername="postgresql")
        message = HumanMessage(content="同期化前の会話")
        checkpoint = empty_checkpoint()
        checkpoint["channel_values"]["messages"] = [message]
        checkpoint["channel_versions"]["messages"] = 1
        config: RunnableConfig = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}

        # 試験実施
        async with await AsyncConnection[DictRow].connect(
            url.render_as_string(hide_password=False),
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
            options="-c search_path=app",
        ) as old_connection:
            old_saver = AsyncPostgresSaver(old_connection)
            await old_saver.setup()
            try:
                await old_saver.aput(config, checkpoint, {}, {"messages": 1})
                with pg_conn.get_psycopg_pool() as pool:
                    resumed = PostgresSaver(pool).get_tuple(config)
            finally:
                await old_saver.adelete_thread(thread_id)

        # 結果検証
        assert resumed is not None
        assert resumed.checkpoint["id"] == checkpoint["id"]
        assert resumed.checkpoint["channel_values"]["messages"] == [message]
