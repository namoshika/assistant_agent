import os
from collections.abc import Callable, Sequence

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
