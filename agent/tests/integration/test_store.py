import pytest
from sqlalchemy import text

from assistant_agent.store import PostgresStoreConnector


class TestPostgresStoreConnector:
    @pytest.mark.integration
    async def test_get_engine_01(self, pg_conn: PostgresStoreConnector) -> None:
        """get_engine が AsyncEngine を返すこと.

        観点1: AsyncEngine インスタンスが返ること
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
        async with engine.connect() as conn:
            result = (await conn.execute(text("SELECT 1"))).scalar()
        assert result == 1
