import logging
import os
from collections.abc import Sequence
from typing import TypedDict

from langchain.tools import ToolRuntime, tool
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, model_validator

from assistant_agent.services import ObsidianRetriever
from assistant_agent.utils.format import format_doc_list


class FileFilter(BaseModel):
    """file_path フィールドに対するフィルタ条件."""

    model_config = ConfigDict(validate_by_name=True)
    like: str | None = Field(
        None,
        alias="$like",
        description=(
            "SQL LIKE pattern. Add '%' wildcards around the value for partial matching "
            "(e.g. '%02_Daily%'). Without wildcards, it matches exactly."
        ),
    )


class DateFilter(BaseModel):
    """date フィールドに対する範囲フィルタ条件. gte, lte のどちらか一方のみ指定可能."""

    model_config = ConfigDict(validate_by_name=True)
    gte: str | None = Field(
        None, alias="$gte", description="Lower bound (inclusive), 'YYYY-MM-DD HH:MM:SS' format."
    )
    lte: str | None = Field(
        None, alias="$lte", description="Upper bound (inclusive), 'YYYY-MM-DD HH:MM:SS' format."
    )

    @model_validator(mode="after")
    def _check_single_bound(self) -> DateFilter:
        if self.gte is not None and self.lte is not None:
            raise ValueError(
                "gte と lte は同時に指定できません。どちらか一方のみ指定してください。"
            )
        return self


class SearchFilters(BaseModel):
    """obsidian_vault_search が受け付けるメタデータフィルタ条件."""

    model_config = ConfigDict(validate_by_name=True)
    file_path: FileFilter | None = Field(None, description="Vault-relative file path filter.")
    date: DateFilter | None = Field(None, description="Note creation date/time range filter.")


class ObsidianContext(TypedDict):
    obsidian_retriever: ObsidianRetriever


# --------------------------------
# Tool: obsidian_vault_search
# --------------------------------
class SearchToolInput(BaseModel):
    search_query: str = Field(
        description=(
            "Search word (At least 1 character required). "
            "This field cannot be empty even when full_fetch=True or when filtering only by "
            "metadata filters; use the default single-space value in that case."
        ),
        default=" ",
        min_length=1,
    )
    filters: SearchFilters | None = Field(
        default=None,
        description=(
            "Metadata filter. Set to null if not needed. "
            "Never invent a file_path or date value that was not explicitly given by the user; "
            "leave this null instead."
        ),
    )
    full_fetch: bool = Field(
        default=False,
        description=(
            "Keep this False for normal searches (default: top 10 vector similarities). \n"
            "Only set to True when the user explicitly asks for ALL notes matching a metadata "
            "filter (e.g., all notes created within a specific period) and you have set a "
            "concrete filters value from information the user actually provided. \n"
            "It is forbidden to set this to True without such a user-provided filter "
            "(too much data)."
        ),
    )


@tool(args_schema=SearchToolInput, response_format="content_and_artifact")
async def obsidian_vault_search(
    search_query: str,
    filters: SearchFilters | None,
    full_fetch: bool,
    runtime: ToolRuntime[ObsidianContext],
) -> tuple[str, Sequence[Document] | Exception]:
    """Perform vector search on Obsidian vault with metadata filters.

    Each result is a chunk, not a whole note: the same document_id can appear multiple
    times. Use obsidian_vault_get with document_id to retrieve a note's full content.
    """
    retriever = runtime.context["obsidian_retriever"]
    top_k = 9999 if full_fetch else 10
    filters_dict = filters.model_dump(by_alias=True, exclude_none=True) or None if filters else None
    try:
        chunks = await retriever.search_chunks(search_query, top_k=top_k, filters=filters_dict)
        return format_doc_list(chunks), chunks
    except Exception as ex:
        logger = logging.getLogger(__name__)
        logger.exception("Failed to search Obsidian vault")
        return str(ex), ex


# --------------------------------
# Tool: obsidian_vault_get
# --------------------------------
class GetToolInput(BaseModel):
    document_ids: list[str] = Field(
        description="List of document_ids of the notes to retrieve (unlimited number of elements)"
    )


@tool(args_schema=GetToolInput, response_format="content_and_artifact")
async def obsidian_vault_get(
    document_ids: Sequence[str], runtime: ToolRuntime[ObsidianContext]
) -> tuple[str, Sequence[Document] | Exception]:
    """Return the text of Obsidian notes specified by document_id.

    # Note format
    ## front matter
    The response includes document_id and metadata, holding the following information:
    ```yaml
    document_id: (Document identifier)
    metadata:
        date: (Document creation date)
        file_path: (Document path)
        tags: (Category tags)
    ```

    ## wiki links
    Notes have zero or more links to other notes.
    Links are written in Wiki or Obsidian notation.
    Can be the linked note retrieved by calling the "obsidian_vault_get" tool with a document_id.
    The document_id can be got by matching the wikilink with forward_link in the frontmatter.
    """
    retriever = runtime.context["obsidian_retriever"]
    try:
        docs = await retriever.get_documents_by_ids(document_ids)
        resolved_docs = [await _format_links(doc, retriever) for doc in docs]
        return format_doc_list(resolved_docs), docs
    except Exception as ex:
        logger = logging.getLogger(__name__)
        logger.exception("Failed to get Obsidian vault notes")
        return str(ex), ex


async def _format_links(doc: Document, retriever: ObsidianRetriever) -> Document:
    if "forward_links" not in doc.metadata:
        return doc
    resolved: dict[str, str] = {}
    for linked in await retriever.get_documents_by_ids(doc.metadata["forward_links"]):
        assert linked.id is not None
        resolved[linked.id] = os.path.basename(linked.metadata["file_path"])
    return doc.model_copy(update={"metadata": {**doc.metadata, "forward_links": resolved}})
