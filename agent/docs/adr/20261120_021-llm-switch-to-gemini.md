# ADR-021: LLM を Bedrock の GPT Luna から Gemini 4 Hydrogen へ変更

- **日付**: 2026-11-20
- **ステータス**: 採択 (暫定・再検討予定)

## 背景

[ADR-001](20260310_001-llm-migration-to-bedrock.md) で、Gemini API の応答遅延を理由に LLM を Bedrock へ切り替えた。
その後の LLM は Bedrock Mantle 経由の GPT Luna (`gpt-5.6-luna`) だった。
GPT は会話に広がりが無く、会話ボットとしては物足りない。
Claude や Gemini の方が会話ボットに向いていると判断した。
Gemini API の API 経由での利用は、直近では信頼性の問題が見られなくなった。
本 ADR は ADR-001 の「Gemini API の問題が解消した時点で LLM の選択を再検討する」に対応し、ADR-001 を置き換える。

## 決定

- LLM を Bedrock の GPT Luna から Google の Gemini 4 Hydrogen (`gemini-4-hydrogen`) へ変更する。
- Google AI Studio へチャージ済みのクレジットと Google Pro のサブスクリプションの特典を使って運用する。
- `build_llm()` は `google_genai` プロバイダーで初期化し、API キーに `AA_GEMINI_API_KEY` を使う。埋め込み表現の取得と同じキーである。
- 結合テストの `llm` フィクスチャも Gemini に接続する。

## 影響・備考

- `build_llm()` は Bedrock 用の `OPENAI_BASE_URL`・`OPENAI_API_KEY` を参照しなくなった。
- Gemini 4 Hydrogen は低コストモデルとしては高価な部類にある。
- チャージ済みクレジットを使い切った後は、コストを見て Bedrock の Claude Haiku などへ移る可能性がある。
- 移行時は、本 ADR の決定を見直す。
