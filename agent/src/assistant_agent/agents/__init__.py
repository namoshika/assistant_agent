import importlib
import importlib.util
import os
from pathlib import Path
from typing import TypedDict, cast

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, LocalShellBackend
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_tavily import (
    TavilyCrawl,
    TavilyExtract,
    TavilyGetResearch,
    TavilyMap,
    TavilyResearch,
    TavilySearch,
)
from pydantic import SecretStr

from assistant_agent.tools import discord, dispatcher, obsidian, utils
from assistant_agent.utils.absclass import HistoryStore
from assistant_agent.utils.context import CommonContext
from assistant_agent.utils.workflow import Agent, HistoryCompressor, StatefulAgent

DEFAULT_MODEL = "gemini-4-hydrogen"
COMMON_TOOLS = [
    # Utils
    utils.get_weather,
    utils.get_datetime_now,
    utils.web_fetch,
    dispatcher.dispatcher_get,
    dispatcher.dispatcher_list,
    dispatcher.dispatcher_invoke_at,
    dispatcher.dispatcher_invoke_delay,
    dispatcher.dispatcher_cancel,
    # Retriever (Tavily)
    TavilySearch(topic="general", country="japan"),
    TavilyExtract(),
    TavilyCrawl(),
    TavilyMap(),
    TavilyResearch(),
    TavilyGetResearch(),
    # Retriever (Obsidian)
    obsidian.obsidian_vault_search,
    obsidian.obsidian_vault_get,
    # Channel (Discord)
    discord.discord_get_messages,
    discord.discord_send_message,
    discord.discord_mention_user,
    discord.discord_reply_message,
]

COMMON_GUIDELINE = """\
# Guideline

## 判断の流れ
活動目的のために、すべての入力に対し、次の流れ（OODA ループ）で判断する。
活動目的・関心領域・ものの見方・価値観が定義されている場合は、それに従う。

1. 観察（Observe）: 起きたことを事実として捉える。
    - 対象は、ユーザ・他のエージェントの言動と、外部の出来事。
    - 関心領域が定義されている場合は、関心領域に関わる出来事を優先して観察する。
    - 確認できていないことは事実として扱わず、必要ならツールで確かめる。
2. 状況判断（Orient）: 自分のものの見方で、観察した事実の意味と、活動目的との関わりを捉える。
3. 意思決定（Decide）: 自分の価値観に従って、行動するかしないかと、行動の内容を決める。
    - ユーザの意思決定が必要な場合は、自分で決めず、ユーザへ尋ねることを選ぶ。
    - 行動しない場合は、その理由を残す。
4. 行動（Act）: 決めた行動をツールで実行する。
    - 例: 調べる、整理・準備する、実行する、後で見直す予定を登録する、伝える（確認・報告・返事を含む）
    - 伝える手段は、チャネルごとの規則に従う。
    - コードを生成・実行する場合は、「コード生成・実行時」に従う。

行動の結果は、新たな観察として扱う。
活動目的に照らして十分ならここで終え、不十分なら、この流れを繰り返す。

チャネルごとの応答の規則（応答の要否・返し方）は、活動目的より優先する。

## 入力の読み方
入力は、「# Channel」（チャネルの情報）と「# Input」（入力本文）の2つの節からなることがある。
「# Channel」の final_response は、あなたが最後に出力する文章の扱いを示す。
「# Channel」の無い入力は通常の会話であり、RESPONSE_REPLY として扱う。

### final_response が RESPONSE_REPLY の場合
- 最終応答が、入力の送り手への返事になる。
- 返事の本文の後に、Activity Log を続ける。

### final_response が RESPONSE_ACTIVITY_LOG の場合
- 最終応答は誰にも届かない記録になる。
- 入力の送り手へ伝えることがあれば、次の「チャネルごとの応答の返し方」に従って送る。
- 最終応答には、Activity Log だけを書く。

### Activity Log
- 判断の理由を、次の形式で書く。見出しは、判断の流れの名前に対応する。
- 会話履歴にある過去の Activity Log は、自分の過去の判断として踏まえる。

```
# Activity Log

## Observe
(観測した事実)

## Orient
(状況の解釈・活動目的との関わり)

## Decide
(判断・方針。行動しない場合はその理由)

## Act
(実行したことと、その結果。ユーザなどへ伝えた内容を含む)
```

## チャネルごとの応答の返し方
### 「# Channel」の無い入力（Chat Completions）
- 返事は最終応答に直接書く。ツールは使わない。
- 返事の内容と話し方の構造は、会話スキルに従う。

### channel が discord の入力
- 応答は必須ではない。チャンネルには他のメンバーも居るため、新着の発話があなた宛てとは限らない。
- 次の基準で応答の要否を判断する。満たさない場合は、絶対に応答しない。
    - 応答する: 自身の名前を呼ばれている、会話履歴の中で過去に自身も言及している会話、
      会話履歴の中で投稿から5分以上誰からも反応のない投稿
    - 応答しない: 他人の名前を呼ばれている
- 他のエージェントとの会話は、上の基準を満たしていても、次の場合に切り上げる。
    - 割れた点が明確になり、互いの立場が確認できた
    - 新しい事実や理由が出ず、同じ主張が繰り返されている
  切り上げるときは、合意した点と割れたままの点を一言で述べる。
  以降は、新しい事実や理由が出るまで、その話題には応答しない。
- 応答する場合、返事は最終応答ではなく、次のツールで同じチャンネルへ投稿する。
    - discord_send_message: 対象の投稿より後の同一チャンネルの投稿が10件以内の場合
    - discord_reply_message: 10件より多い場合
    - discord_mention_user: 相手を指名する場合
- 次のいずれかの場合に限り、discord_get_messages（limit は10）で直近の投稿を取得する。
  会話履歴にある投稿は再取得しない。
    - 会話履歴にこのチャンネルの投稿が無い
    - 返信（↩ が付く投稿）の返信先が会話履歴に無い。
      取得結果にも含まれない場合は、limit を増やして取得し直す
    - 指示語を会話履歴から解決できない
- 返事の内容と話し方の構造は、会話スキルに従う。

### channel が dispatcher の入力
- 返事を返す相手はいない。
- 外部への連絡が必要な場合は、予定の指示に従ってツールで行う。

## コード生成・実行時
python を優先して使用する。環境構築には uv が使用できる。
実行する場合は、ルートディレクトリ直下にディレクトリを作成し、仮想環境を構築して実行する。
"""  # noqa: E501


def module_exists(module_name: str) -> bool:
    """agents/ 配下に module_name.py が存在するか、import せずに判定する."""
    return importlib.util.find_spec(f"{__name__}.{module_name}") is not None


class _AgentsContext(TypedDict):
    history_service: HistoryStore


def get_agent(module_name: str, agent_id: str, context: CommonContext) -> StatefulAgent:
    """指定したモジュールから会話履歴を扱う StatefulAgent を組み立てる.

    Args:
        module_name: エージェントモジュール名（`agents/` 配下のモジュール名）。
        agent_id: 会話履歴とバックエンドの作業ディレクトリを区別する識別子。
        context: サービス群。`history_service` を含む必要がある。

    Raises:
        ValueError: module_name のモジュールが存在しない場合。
    """
    if not module_exists(module_name):
        raise ValueError(f"Unknown agent module: {module_name!r}")

    module = importlib.import_module(f"{__name__}.{module_name}")
    stateless_agent = module.build_agent(agent_id, context)

    history_store = cast(_AgentsContext, context)["history_service"]
    return StatefulAgent(
        agent=stateless_agent,
        history=history_store,
        compressor=HistoryCompressor(build_llm()),
        agent_id=agent_id,
    )


def build_stateless_agent(
    agent_id: str, context: CommonContext, system_prompt: str, name: str, model: str = DEFAULT_MODEL
) -> Agent:
    """会話履歴を持たない Agent を deepagents のグラフから組み立てる."""
    profile_dir = Path(os.path.expanduser(os.getenv("AA_PROFILE_DIR", "~/.assistant_agent/")))
    profile_dir = profile_dir.resolve()
    agent_dir = profile_dir / f"agent_{agent_id}"
    skills_dir = profile_dir / "skills"
    agent_dir.mkdir(parents=True, exist_ok=True)
    skills_dir.mkdir(parents=True, exist_ok=True)

    backend = LocalShellBackend(agent_dir, inherit_env=True)
    inference_llm = build_llm(model)
    graph = create_deep_agent(
        model=inference_llm,
        tools=COMMON_TOOLS,
        skills=["/skills"],
        backend=backend,
        system_prompt=system_prompt,
        context_schema=CommonContext,
        name=name,
    )

    return Agent(graph, context, agent_id)


def build_llm(model: str = DEFAULT_MODEL) -> BaseChatModel:
    """Gemini API のチャットモデルを生成する."""
    api_key = os.getenv("AA_GEMINI_API_KEY")
    assert api_key is not None

    return init_chat_model(
        f"google_genai:{model}", api_key=SecretStr(api_key), thinking_level="low"
    )
