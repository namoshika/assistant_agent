from collections.abc import Iterator
from pathlib import Path

from langchain_core.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from obsidian_parser import Vault

from assistant_agent.loaders.markdown import MarkdownLoader, path_to_document_id


class ObsidianLoader(BaseLoader):
    """Vault ディレクトリをロードし、forward_links を含む Document を返す.

    obsidianmd-parser で Document を生成する。
    forward_links の各値はリンク先ノートの document_id (UUID5)。
    """

    def __init__(self, vault_path: Path) -> None:
        """Construct ObsidianReader."""
        self._vault_path = vault_path

    def lazy_load(self) -> Iterator[Document]:
        """Vault ディレクトリからドキュメントをロードし、メタデータを付与する."""
        vault_path = self._vault_path.resolve()
        vault = Vault(vault_path)
        for note in vault.notes:
            rel_path = str(note.path.relative_to(vault_path))
            doc = next(MarkdownLoader(note.path).lazy_load())
            doc.id = path_to_document_id(rel_path)
            doc.metadata["file_path"] = rel_path
            doc.metadata["file_name"] = note.path.name
            doc.metadata["forward_links"] = self._extract_forward_links(rel_path, vault)
            yield doc

    def _extract_forward_links(self, rel_path: str, vault: Vault) -> list[str]:
        """Document のwikilinks を document_id (UUID5) に解決して返す."""
        note = vault.get_note(rel_path)
        if note is None:
            return []
        result = []
        for link in note.wikilinks:
            target = vault.get_note(link.target)
            if target is not None:
                target_path = str(target.path.relative_to(vault.path))
                result.append(path_to_document_id(target_path))
        return result
