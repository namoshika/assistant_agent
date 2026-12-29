from collections.abc import Awaitable, Callable

import pytest
from langchain_core.documents import Document
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from assistant_agent.entities import postgres
from assistant_agent.entities.base import VaultUtils
from assistant_agent.store import PostgresStoreConnector


class TestObsidianFields:
    @pytest.mark.integration
    async def test_backlink_filter_01(
        self,
        pg_conn: PostgresStoreConnector,
        create_test_table: Callable[[str, type, str], Awaitable[type]],
    ):
        """postgres.DocumentFields.backlink_filter が forward_links でフィルタできること.

        観点1: forward_links に document_id を含む行のみ返ること
        """
        # 試験準備
        engine = pg_conn.get_engine()
        entity_cls = await create_test_table("assets", postgres.ObsidianFields, "backlink_filter")
        async with AsyncSession(engine) as session:
            await session.execute(
                insert(entity_cls),
                [
                    {
                        "document_id": "id-A",
                        "document_metadata": {"forward_links": ["id-B"]},
                        "document_content_hash": "hash-a",
                        "content": "A",
                        "file_path": "A.md",
                    },
                    {
                        "document_id": "id-B",
                        "document_metadata": {"forward_links": []},
                        "document_content_hash": "hash-b",
                        "content": "B",
                        "file_path": "B.md",
                    },
                ],
            )
            await session.commit()

        # 試験実施
        async with AsyncSession(engine) as session:
            rows = (
                await session.scalars(select(entity_cls).where(entity_cls.backlink_filter("id-B")))
            ).all()

        # 結果検証
        # 観点1: forward_links に document_id を含む行のみ返ること
        assert len(rows) == 1
        assert rows[0].document_id == "id-A"


class TestVaultUtils:
    @pytest.mark.integration
    async def test_sync_docs_01(
        self,
        pg_conn: PostgresStoreConnector,
        pg_entity_obs: type[postgres.DocumentFields],
        docs_obs: list[Document],
    ):
        """sync() を呼び出した時、引数として渡されたドキュメントで raw テーブルを洗い替えできる.

        観点1（1回目 sync）: raw に 3 件が正しく格納される
        観点2（2回目 sync）: A が更新され、C が削除され、B の内容が不変
        観点3（3回目 sync）: B のメタデータのキー順だけを変えても B のハッシュが変わらない
        """
        # 試験準備
        raw_entity = pg_entity_obs
        sa_engine = pg_conn.get_engine()
        note_a, note_b, note_c = docs_obs[:3]
        doc_a_modified = Document(
            id=note_a.id,
            page_content="changed content",
            metadata=note_a.metadata,
        )

        # 試験実施
        await VaultUtils.sync_docs([note_a, note_b, note_c], sa_engine, raw_entity)

        # 結果検証
        # 観点1
        async with AsyncSession(sa_engine) as session:
            raw_rows = {row.document_id: row for row in await session.scalars(select(raw_entity))}
        assert len(raw_rows) == 3
        for note in (note_a, note_b, note_c):
            assert note.id is not None
            row = raw_rows[note.id]
            assert row.content == note.page_content
            assert row.file_path == note.metadata["file_path"]
        initial_hashes = {doc_id: row.document_content_hash for doc_id, row in raw_rows.items()}

        # 試験実施
        await VaultUtils.sync_docs([doc_a_modified, note_b], sa_engine, raw_entity)

        # 結果検証
        # 観点2: A が更新され、C が削除され、B の内容が不変
        async with AsyncSession(sa_engine) as session:
            raw_rows = {row.document_id: row for row in await session.scalars(select(raw_entity))}
        assert note_a.id is not None
        assert raw_rows[note_a.id].content == "changed content"
        assert note_c.id not in raw_rows
        assert raw_rows[note_a.id].document_content_hash != initial_hashes[note_a.id]
        assert note_b.id is not None
        assert raw_rows[note_b.id].document_content_hash == initial_hashes[note_b.id]

        # 試験実施
        note_b_reordered = Document(
            id=note_b.id,
            page_content=note_b.page_content,
            metadata=dict(reversed(note_b.metadata.items())),
        )
        await VaultUtils.sync_docs([doc_a_modified, note_b_reordered], sa_engine, raw_entity)

        # 結果検証
        # 観点3: B のメタデータのキー順だけを変えても B のハッシュが変わらない
        async with AsyncSession(sa_engine) as session:
            raw_rows = {row.document_id: row for row in await session.scalars(select(raw_entity))}
        assert raw_rows[note_b.id].document_content_hash == initial_hashes[note_b.id]
