# ADR-023: エージェントの再非同期化

- **日付**: 2026-12-29
- **ステータス**: 採択

## 背景

AgentBricks への移植では、MCP ツールを `agent.toml` で定義して取得する。
この方法で取得するツールは非同期版のため、エージェントは非同期ツールに対応する必要がある。

## 決定

- エージェントを非同期実行（`ainvoke`）へ戻す。呼び出し経路、ツール、DB アクセスも非同期にする。
- 非同期実行で mlflow トレースの span がネストする問題（ADR-018）は、`mlflow>=3.19.0` で解消する。

> [Tracing] Fix `run_tracer_inline` nesting async LangGraph spans under already-ended spans (#28790, @mlflow-app)
>
> （[MLflow v3.19.0 リリースノート](https://github.com/mlflow/mlflow/releases/tag/v3.19.0)、[mlflow/mlflow#28790](https://github.com/mlflow/mlflow/pull/28790)）
