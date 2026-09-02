# Hello Agent World
AI エージェント開発を学習する用の砂場。

## 実行・デプロイ手順

```sh
# スコープ作成
databricks secrets create-scope assistant_agent --profile DEFAULT

# シークレット値の登録
databricks secrets put-secret assistant_agent bedrock_api_key --string-value <BEDROCK_API_KEY>
databricks secrets put-secret assistant_agent discord_bot_token --string-value <DISCORD_BOT_TOKEN>
databricks secrets put-secret assistant_agent gemini_api_key --string-value <GEMINI_API_KEY>
databricks secrets put-secret assistant_agent tavily_api_key --string-value <TAVILY_API_KEY>


# アプリデプロイ
databricks bundle deploy -t dev --profile DEFAULT
databricks bundle run agent -t dev --profile DEFAULT
databricks bundle run chatbot -t dev --profile DEFAULT
```
