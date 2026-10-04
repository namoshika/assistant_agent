from pathlib import Path

from assistant_agent.loaders.directory import load_directory
from assistant_agent.loaders.markdown import MarkdownLoader

VAULT_PATH = Path(__file__).parent.parent.parent / "data" / "vault"


def test_load_directory_01():
    """load_directory が glob 指定したディレクトリ配下を loader_cls でロードするか確認.

    観点1: *.md 全件が取得され、file_path / file_name が Document.metadata に存在すること
    観点2: 走査順がファイル名の昇順で安定していること
    """
    # 試験実施
    docs = load_directory(VAULT_PATH, glob="*.md", loader_cls=MarkdownLoader)

    # 結果検証
    # 観点1
    assert len(docs) == 3
    for d in docs:
        assert "file_path" in d.metadata
        assert "file_name" in d.metadata

    # 観点2
    assert [d.metadata["file_name"] for d in docs] == ["note_a.md", "note_b.md", "note_c.md"]
