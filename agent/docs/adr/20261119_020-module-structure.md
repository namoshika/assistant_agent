# ADR-020: `assistant_agent` パッケージのモジュール構成

- **日付**: 2026-11-19
- **ステータス**: 採択
- **置き換え**: ADR-011 (`assistant_agent` パッケージのモジュール構成)

## 背景

ADR-011 の記録後、LlamaIndex の廃止（コミット `d6f69a4`）、常駐エージェントの導入（ADR-013）、ツール・サービスのサブパッケージ化、`Agent` のステートレス化（ADR-019）により構成が大きく変わった。
現在のモジュール構成と各モジュールの責務を記録し直す。

## 決定

### パッケージ構成

```
src/assistant_agent/
├── agent_bot.py        # 常駐エージェントのエントリポイント（solbot コマンド）
├── agent_server.py     # OpenAI Chat Completions API 互換サーバーのエントリポイント
├── evaluate.py         # mlflow による評価
├── store.py            # PostgreSQL の StoreConnector 実装
├── agents/             # エージェントの組み立て
├── entities/           # SQLAlchemy の ORM エンティティ定義
├── loaders/            # ファイルからの Document 読み込み
├── services/           # 外部システム・DB を扱うサービス
├── tools/              # LangChain ツール
└── utils/              # 複数エージェントで共通の抽象クラス・部品
```

### 各モジュールの責務

| モジュール | 責務 |
|---|---|
| `agent_bot.py` | `init_harness()` でサービスと `StatefulAgent` を組み立て、Discord・Dispatcher の入力と配線して常駐させる |
| `agent_server.py` | `init_harness()` が返すエージェントを `ChatAgentAdapter` で包み、`ChatCompletion` で公開する |
| `evaluate.py` | `ResponsesAgent`、`ChatAgent` を評価データセットで評価する |
| `store.py` | `PostgresStoreConnector`。同期 SQLAlchemy エンジン、ベクトルストアを提供する |
| `agents/__init__.py` | `get_agent()` でエージェントモジュールを読み込み、`StatefulAgent` を組み立てる。共通のツール一式、`build_stateless_agent()`、`build_llm()` を持つ |
| `agents/{name}.py` | エージェントごとのシステムプロンプトと `build_agent()` |
| `entities/base.py` | DB 非依存の共通カラム定義（`DocumentFields`、`ChunkFields`、`DispatchFields`、`HistoryFields` 等）と `VaultUtils` |
| `entities/postgres.py` | PostgreSQL のエンティティ（Vault、チャンク、予定、会話履歴） |
| `loaders/` | Markdown・Obsidian Vault・ディレクトリの読み込みと、パスから `document_id` の生成（ADR-008） |
| `services/discord.py` | `DiscordService`（Bot の送受信）と `DiscordChannel`（新着の発信） |
| `services/dispatcher.py` | `DispatcherService`（予定の登録・解除・参照）と `DispatcherChannel`（予定の発火） |
| `services/history.py` | `HistoryService`。エージェントごとの会話履歴と要約を DB に保存する |
| `services/retriever.py` | Vault レトリーバーの共通基底 `RetrieverBase` |
| `services/obsidian.py`、`services/sample.py` | Obsidian Vault、Wikipedia サンプルのレトリーバー |
| `tools/` | Discord、Dispatcher、Obsidian、サンプル検索、汎用（時刻・天気・URL 取得）のツール |
| `utils/absclass.py` | `StoreConnector`、`HistoryStore`、`Emitter`、`Receiver`、`ActiveEmitter`、`AgentInvocation` |
| `utils/context.py` | `InvocationContext`、`CommonContext`、サービスを登録・生成する `ContextRegistry` |
| `utils/workflow.py` | `Agent`、`StatefulAgent`、`HistoryCompressor`、`BroadcastPipe`、`MergePipe`、`LogWriter` |
| `utils/serving.py` | `ChatCompletion`。OpenAI Chat Completions API 互換のエンドポイントを FastAPI に公開する（ADR-010） |
| `utils/mlflow.py` | `ChatAgentAdapter`、`LangGraphResponsesAgent` |
| `utils/dispatcher.py` | `DispatcherMaintenance`。予定を Markdown ファイルへ書き出し・取り込みする |
| `utils/format.py` | Document のリストをエージェント向けのテキストに整形する |

### 配置の方針

- `services/` の各モジュールは、サービスを生成する `build()` を `ContextRegistry.register()` で登録する。`services/__init__.py` の import で登録が発火する。
- ツールは `ToolRuntime` の `runtime.context` からサービスを取り出す（ADR-003 の方針を継承）。
- エージェントモジュールは `agents/` に置き、`get_agent()` がモジュール名で読み込む。`agents/.gitignore` が `*.py` を無視するため、git で追跡するのは `__init__.py`、`sample.py` のみ。
- `utils/` は複数エージェントで共通の部品を置く（ADR-004 の方針を継承）。DB 非依存の定義は `entities/base.py`、`utils/absclass.py` に置く。

## 影響・備考

- ADR-011 の `pack.py`（mlflow モデル登録のエントリポイント）は廃止された。サーバーは `agent_server.py` を `fastapi run` で起動し、Databricks Apps でも `app.yaml` から同様に起動する。
