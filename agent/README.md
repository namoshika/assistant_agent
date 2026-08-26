# Assistant Agent

## 前提

PostgreSQL・pgvector の DB サーバーを別途用意する。

VSCode の Dev Container 内の `agent/` で `uv sync --locked` を実行する。接続情報は `.env` に設定し、MLflow の保存先を用意する。

## DB 初期設定

新規環境向けの例。DB 名・ロール名は `.env` に合わせ、管理者ロールの psql で実行する。既存環境は不足する設定だけを行う。

```sql
CREATE ROLE assistant_agent LOGIN;
\password assistant_agent
CREATE DATABASE assistant_dev OWNER assistant_agent;

\connect assistant_dev
CREATE SCHEMA app AUTHORIZATION assistant_agent;
CREATE SCHEMA assets AUTHORIZATION assistant_agent;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
```

Notebook とアプリは同じ接続ロールを使い、DB・`app`・`assets`・アプリのテーブルをそのロールの所有とする。既存環境も所有者・権限を確認する。

仕様：[スキーマ](https://www.postgresql.org/docs/17/sql-createschema.html)、[権限](https://www.postgresql.org/docs/17/sql-grant.html)、[pgvector](https://github.com/pgvector/pgvector)。

## Notebook

カーネルは `.venv`、作業ディレクトリは各 Notebook の配置先とする。

コンテンツ取り込みは任意。原文投入は対象テーブルの全件置換となる。

## 起動

同じコンテナの VSCode ターミナルで、`agent/` から起動する。

```sh
uv run --env-file .env fastapi run --host 0.0.0.0
```

## 本番 (Docker)

```sh
docker compose --profile prod up
```
