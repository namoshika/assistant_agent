---
paths:
  - src/**/*
---
# ソース方針

## ディレクトリ

- `src/assistant_agent/`: ソースコード
- `src/assistant_agent/utils/`: 共通ソースコード (ローカルと Databricks の両環境を念頭に置く)

## docstring

Google スタイルで書く（ruff の `convention = "google"` で検査する）。

- 要約行は1行で書き、末尾を `.` にする
- 本文は、理由・前提・副作用など、コードから読み取れない事柄がある場合のみ書く
- `Args:`、`Returns:`、`Raises:` は、型ヒントだけでは意味が分からない引数・戻り値、または呼び出し元が扱う例外がある場合のみ書く。`Args:` を書く場合はすべての引数を記載する
- クラスの属性（`TypedDict`、dataclass のフィールド等）の説明は `Attributes:` に書く
- private メソッドも同じ書き方にする
- テストの docstring は `test_policy.md` に従う
