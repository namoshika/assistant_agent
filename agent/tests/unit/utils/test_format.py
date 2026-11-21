import yaml
from langchain_core.documents import Document

import assistant_agent.utils.format as fmt


def test_format_doc_list_01():
    """Document リストから整形済み文字列を返せるか確認.

    観点1: 戻り値が文字列である
    観点2: 引数省略時、file_path の basename が表題として出力される
    観点3: metadata から document_content_hash のみが除外され、他のキーは frontmatter に表示される
    """
    # 試験準備
    doc_with_meta = Document(
        page_content="ノート本文",
        metadata={
            "file_path": "folder/note.md",
            "tags": "YAML 日本語テキスト",
            "document_content_hash": "internal-hash-should-not-leak",
        },
    )
    doc_without_meta = Document(
        page_content="リンクなし本文", metadata={"file_path": "folder/plain.md"}
    )

    # 試験実施
    result = fmt.format_doc_list([doc_with_meta, doc_without_meta])

    # 結果検証
    # 観点1
    assert isinstance(result, str)
    # 観点2
    assert "note.md" in result
    # 観点3
    assert "ノート本文" in result
    assert "YAML 日本語テキスト" in result
    assert "folder/note.md" in result
    assert "internal-hash-should-not-leak" not in result
    assert "リンクなし本文" in result


def test_format_doc_list_02():
    """format_doc_list に extract_title/extract_meta を渡した場合の観点を確認.

    観点1: extract_title の戻り値が表題として使われる
    観点2: extract_meta の戻り値が frontmatter として使われる
    観点3: extract_meta が空文字列を返す場合、frontmatter ブロックが出力されない
    観点4: document_content_hash のみの metadata に既定の extract_meta を使う場合、
        除外後に空となり frontmatter ブロックが出力されない
    """
    # 試験準備
    doc = Document(page_content="本文", metadata={"document_content_hash": "hash-only"})

    # 試験実施
    result_custom = fmt.format_doc_list(
        [doc], extract_title=lambda doc: "カスタム表題", extract_meta=lambda doc: "custom: meta"
    )
    result_empty_meta = fmt.format_doc_list(
        [doc], extract_title=lambda doc: "カスタム表題", extract_meta=lambda doc: ""
    )
    result_hash_only = fmt.format_doc_list([doc], extract_title=lambda doc: "カスタム表題")

    # 結果検証
    # 観点1
    assert "カスタム表題" in result_custom
    # 観点2
    assert "custom: meta" in result_custom
    # 観点3
    assert "```yaml" not in result_empty_meta
    # 観点4
    assert "```yaml" not in result_hash_only


def test_format_channel_input_01():
    """チャネルの入力を、YAML のヘッダーと入力本文に整形できるか確認.

    観点1: ヘッダーに channel、final_response、description、fields の各項目がこの順で出力され、
        ヘッダーに続けて入力本文が出力される
    観点2: description、fields を省略すると、対応する項目が出力されない
    観点3: ヘッダーが YAML として解釈でき、渡した値が型も含めて一致する
    """
    # 試験準備
    fields = {"channel_id": 111, "guild_id": 222}

    # 試験実施
    full = fmt.format_channel_input("discord", "本文", description="説明", fields=fields)
    minimal = fmt.format_channel_input("dispatcher", "本文")

    # 結果検証
    header = _load_header(full)
    # 観点1
    assert list(header) == ["channel", "final_response", "description", "channel_id", "guild_id"]
    assert full.index("```yaml") < full.index("本文")
    assert full.endswith("本文")
    # 観点2
    assert list(_load_header(minimal)) == ["channel", "final_response"]
    # 観点3
    assert (header["channel"], header["description"]) == ("discord", "説明")
    assert (header["channel_id"], header["guild_id"]) == (111, 222)


def _load_header(text: str) -> dict:
    """整形結果の「# Channel」節の YAML ブロックを辞書として読み込む."""
    return yaml.safe_load(text.split("```yaml\n")[1].split("```")[0])
