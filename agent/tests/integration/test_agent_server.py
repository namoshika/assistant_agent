import pytest
from fastapi.testclient import TestClient


@pytest.mark.integration
def test_chat_completions_01():
    """クライアントからのリクエストを正しく応答できるか確認.

    観点1: GET /api/models でモデル一覧が返ること (model_id が含まれる)
    観点2: POST /api/chat/completions (非ストリーム) でエージェントが呼び出されレスポンスが返ること
        （会話履歴を含む複数メッセージの要求も含む）
    """
    # 試験準備
    from assistant_agent.agent_server import app

    with TestClient(app) as client:
        # 試験実施
        models_resp = client.get("/api/models")
        resp = client.post(
            "/api/chat/completions",
            json={
                "model": "assistant_sample",
                "messages": [{"role": "user", "content": "こんにちは"}],
            },
        )
        history_resp = client.post(
            "/api/chat/completions",
            json={
                "model": "assistant_sample",
                "messages": [
                    {"role": "user", "content": "私の好きな色は青です。覚えておいてください。"},
                    {"role": "assistant", "content": "承知しました。"},
                    {"role": "user", "content": "先ほど伝えた好きな色は何でしたか？"},
                ],
            },
        )

    # 結果検証
    # 観点1: GET /api/models でモデル一覧が返ること (model_id が含まれる)
    assert models_resp.status_code == 200
    model_ids = {m["id"] for m in models_resp.json()["data"]}
    assert "assistant_sample" in model_ids
    # 観点2: POST /api/chat/completions (非ストリーム) でレスポンスが返ること
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "assistant_sample"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"]
    assert history_resp.status_code == 200
    history_body = history_resp.json()
    assert history_body["choices"][0]["message"]["role"] == "assistant"
    assert history_body["choices"][0]["message"]["content"]


@pytest.mark.integration
def test_chat_completions_stream_01():
    """stream=true を指定しても本文を含む非ストリーミング応答を返すこと.

    観点1: chat.completion 形式の JSON 応答が返ること
    観点2: 応答の choices[0].message.content が空でないこと
    """
    # 試験準備
    from assistant_agent.agent_server import app

    # 試験実施
    with TestClient(app) as client:
        resp = client.post(
            "/api/chat/completions",
            json={
                "model": "assistant_sample",
                "messages": [{"role": "user", "content": "こんにちは"}],
                "stream": True,
            },
        )

    # 結果検証
    body = resp.json()
    # 観点1
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    assert body["object"] == "chat.completion"
    # 観点2
    assert body["choices"][0]["message"]["content"]
