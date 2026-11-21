import os
from collections.abc import Callable, Mapping, Sequence

import yaml
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

# --------------------------------
# Utils: format_doc_list
# --------------------------------
_DOCS_OBS_TMPL_STR = """\
{% for doc in docs -%}
title: {{ extract_title(doc) }}
===

{% set meta = extract_meta(doc) -%}
{% if meta -%}
```yaml
{{ meta }}
```
{%- endif %}

{{ doc.page_content }}
{%- if not loop.last %}

---

{% endif %}
{%- endfor -%}
"""


def _default_title(doc: Document) -> str:
    return os.path.basename(doc.metadata["file_path"])


def _default_meta(doc: Document) -> str:
    meta = {k: v for k, v in doc.metadata.items() if k != "document_content_hash"}
    return yaml.safe_dump(meta, allow_unicode=True) if meta else ""


def format_doc_list(
    documents: Sequence[Document],
    extract_title: Callable[[Document], str] = _default_title,
    extract_meta: Callable[[Document], str] = _default_meta,
) -> str:
    """Document オブジェクトのリストを、エージェントが読みやすいテキスト形式に整形する.

    Args:
        documents: 整形対象の Document リスト。
        extract_title: Document から表題文字列を作る関数。
        extract_meta: Document から frontmatter 文字列（YAML）を作る関数。

    """
    return PromptTemplate.from_template(_DOCS_OBS_TMPL_STR, template_format="jinja2").format(
        docs=documents,
        extract_title=extract_title,
        extract_meta=extract_meta,
    )


# --------------------------------
# Utils: format_channel_input
# --------------------------------
_CHANNEL_INPUT_TMPL = """\
# Channel

```yaml
channel: {{ channel }}
final_response: RESPONSE_ACTIVITY_LOG
{% if description -%}
description: {{ description }}
{% endif -%}
{% for key, value in (fields or {}).items() -%}
{{ key }}: {{ value }}
{% endfor -%}
```

# Input

{{ content }}"""


def format_channel_input(
    channel: str,
    content: str,
    description: str | None = None,
    fields: Mapping[str, str | int] | None = None,
) -> str:
    """チャネルの入力を、チャネルの情報（YAML）と入力本文の2節に整形する.

    Args:
        channel: チャネルの種類。
        content: 入力本文。
        description: 入力が何であるかの説明。
        fields: チャネルの情報として追加する項目。値は YAML として解釈できる整数か文字列にする。

    """
    return PromptTemplate.from_template(_CHANNEL_INPUT_TMPL, template_format="jinja2").format(
        channel=channel,
        content=content,
        description=description,
        fields=fields,
    )
