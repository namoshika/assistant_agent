from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.document_loaders.base import BaseLoader
from langchain_core.documents import Document


def load_directory(
    dir_path: str | Path,
    glob: str,
    loader_cls: Callable[..., BaseLoader],
    **loader_kwargs: Any,
) -> list[Document]:
    """dir_path 配下を glob で走査し、各ファイルを loader_cls でロードして返す."""
    docs: list[Document] = []
    for path in sorted(Path(dir_path).glob(glob)):
        if path.is_file():
            docs.extend(loader_cls(str(path), **loader_kwargs).load())
    return docs
