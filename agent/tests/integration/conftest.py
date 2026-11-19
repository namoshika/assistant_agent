import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr
from sqlalchemy import MetaData, text
from sqlalchemy.orm import DeclarativeBase

from assistant_agent.entities import base, postgres
from assistant_agent.entities.postgres import ChunkFields
from assistant_agent.loaders import ObsidianLoader
from assistant_agent.services import ObsidianRetriever
from assistant_agent.store import PostgresStoreConnector


@pytest.fixture(scope="session", autouse=True)
def mlflow_run() -> Iterator[None]:
    """結合テスト全体を1つの mlflow の run にまとめ、トレースを記録する."""
    import mlflow

    # トレース用設定（agent_server.py と同様。logger.exception() から mlflow のトレースIDを
    # 参照できるようにするため、常駐プロセスでも autolog を有効化する）
    mlflow.set_experiment(experiment_name="agent-rag")
    mlflow.openai.autolog()  # pyright: ignore[reportPrivateImportUsage]
    mlflow.gemini.autolog()  # pyright: ignore[reportPrivateImportUsage]
    mlflow.langchain.autolog(run_tracer_inline=True)  # pyright: ignore[reportPrivateImportUsage]

    session_id = f"pytest-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    with mlflow.start_run(run_name=session_id):
        yield


@pytest.fixture()
async def pg_conn() -> AsyncIterator[PostgresStoreConnector]:
    """PostgresStoreConnector (テストごとに生成).

    テスト終了時に、そのテストが使った SQLAlchemy とベクトル検索の接続を解放する。
    """
    conn_str = os.environ.get("AA_PG_CONNECTION_STRING")
    if not conn_str:
        pytest.fail("AA_PG_CONNECTION_STRING が未設定のため失敗")
    async with PostgresStoreConnector(conn_str) as connector:
        connector.connect()
        yield connector


@pytest.fixture()
def test_id() -> str:
    """テストごとに一意な識別子（テーブル名プレフィックス等に使用）."""
    return f"test_{uuid.uuid4().hex[:8]}"


@pytest.fixture()
def create_test_table(
    pg_conn: PostgresStoreConnector, test_id: str
) -> Iterator[Callable[[str, type, str], type]]:
    """テスト専用のテーブルを持つ Entity を作る関数を返し、作ったテーブルをテスト終了時に削除する.

    関数の引数は、スキーマ名、列定義のクラス、テーブル名の接尾辞の順とする。テーブル名は
    test_id を接頭辞とし、テストごとに一意にする。
    """
    engine = pg_conn.get_engine()
    created: list[MetaData] = []

    def create(schema: str, fields: type, suffix: str) -> type:
        class _TestBase(DeclarativeBase):
            metadata = MetaData(schema)

        class _TestEntity(_TestBase, fields):
            __tablename__ = f"{test_id}_{suffix}"

        _TestBase.metadata.create_all(engine)
        created.append(_TestBase.metadata)
        return _TestEntity

    yield create
    for metadata in reversed(created):
        metadata.drop_all(engine)


@pytest.fixture()
def pg_entity_chk(
    pg_conn: PostgresStoreConnector, create_test_table: Callable[[str, type, str], type]
) -> type:
    """テスト専用のテーブルを持つチャンク Entity を返す（pgvector 拡張を有効にする）."""
    with pg_conn.get_engine().begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    return create_test_table("app", ChunkFields, "vectors")


@pytest.fixture()
def pg_entity_dispatch(create_test_table: Callable[[str, type, str], type]) -> type:
    """テスト専用のテーブルを持つ Dispatch Entity を返す."""
    return create_test_table("app", base.DispatchFields, "dispatches")


@pytest.fixture()
def pg_entity_history(create_test_table: Callable[[str, type, str], type]) -> type:
    """テスト専用のテーブルを持つ会話履歴 Entity を返す."""
    return create_test_table("app", base.HistoryFields, "histories")


@pytest.fixture()
def docs_obs() -> list[Document]:
    """ObsidianReader で docs/dataset_obsidian/ から先頭 10 件を取得するフィクスチャ."""
    return ObsidianLoader(Path("docs/dataset_obsidian/")).load()[:10]


@pytest.fixture()
def llm() -> BaseChatModel:
    """実際の Gemini API に接続した ChatModel.

    AA_GEMINI_API_KEY 環境変数が必要。
    """
    api_key = os.environ.get("AA_GEMINI_API_KEY")
    if not api_key:
        pytest.fail("AA_GEMINI_API_KEY が未設定のため失敗")

    return ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen", api_key=SecretStr(api_key), thinking_level="low"
    )


@pytest.fixture()
def pg_entity_obs(create_test_table: Callable[[str, type, str], type]) -> type:
    """テスト専用のテーブルを持つ Vault Entity を返す."""
    return create_test_table("assets", postgres.ObsidianFields, "raw")


@pytest.fixture()
def pg_retriever_obs(
    pg_conn: PostgresStoreConnector, pg_entity_obs: type, pg_entity_chk: type
) -> ObsidianRetriever:
    """実際の PostgreSQL に接続した ObsidianRetriever.

    AA_PG_CONNECTION_STRING と AA_GEMINI_API_KEY 環境変数が必要。
    """
    api_key = os.environ.get("AA_GEMINI_API_KEY")
    if not api_key:
        pytest.fail("AA_GEMINI_API_KEY が未設定のため失敗")

    retriever = ObsidianRetriever(
        pg_conn,
        pg_entity_obs,
        pg_entity_chk,
        RecursiveCharacterTextSplitter(),
        GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            api_key=SecretStr(api_key),
        ),
    )
    retriever.initialize()
    return retriever
