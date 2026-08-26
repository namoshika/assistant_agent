import os
from typing import Any

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr

from assistant_agent.entities import postgres as entities
from assistant_agent.services.retriever import RetrieverBase
from assistant_agent.utils.absclass import StoreConnector
from assistant_agent.utils.context import ContextRegistry


class SampleRetriever(RetrieverBase):
    """レトリーバー参考実装."""


@ContextRegistry.register("sample_retriever")
def build(store_conn: StoreConnector | None = None, **_: Any) -> SampleRetriever | None:
    """Sample レトリーバーを生成する."""
    if store_conn is None:
        return None
    api_key = os.getenv("AA_GEMINI_API_KEY")
    assert api_key is not None
    return SampleRetriever(
        store_conn,
        entities.SampleEntity,
        entities.SampleChunkEntity,
        RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80),
        GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            api_key=SecretStr(api_key),
        ),
        set(),
    )
