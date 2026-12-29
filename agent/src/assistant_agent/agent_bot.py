import logging
import os
import sys
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TypedDict, cast

import mlflow

import assistant_agent.services  # noqa: F401  登録発火（ContextRegistry へ factory を登録）
from assistant_agent import agents
from assistant_agent.config import Config, Mode
from assistant_agent.services.discord import DiscordChannel, DiscordService
from assistant_agent.services.dispatcher import DispatcherChannel, DispatcherService
from assistant_agent.services.history import HistoryService
from assistant_agent.services.obsidian import ObsidianRetriever
from assistant_agent.store import PostgresStoreConnector
from assistant_agent.utils import context, workflow

LOG_DIR = os.getenv("AA_LOG_PATH", "logs")
LOG_LEVEL = os.getenv("AA_LOG_LEVEL", "INFO")
MLFLOW_EXPERIMENT_ID = os.getenv("MLFLOW_EXPERIMENT_ID")

CONFIGS: dict[Mode, Config] = {
    "SAMPLE": Config(mode="SAMPLE", agents={"sample": {}}),
    "MULTI": Config(mode="MULTI", agents={"holo": {}, "rune": {}}),
}


class AgentBotContext(TypedDict):
    """agent_bot.py が使うコンテキスト（CommonContext から取り出す項目の型）."""

    discord_services: dict[str, DiscordService]
    dispatcher_service: DispatcherService
    obsidian_retriever: ObsidianRetriever
    history_service: HistoryService


@asynccontextmanager
async def init_harness(mode: Mode) -> AsyncGenerator[list[workflow.Agent]]:
    """エージェントハーネスを初期化し、`mode` の構成のエージェントを `CONFIGS` の順に返す."""
    # 1. 起動構成を決める。
    config = CONFIGS[mode]
    agent_ids = list(config.agents)

    # 2. ログ出力を構成する（全エージェント共通。標準出力とログファイルへ出力）。
    proj_dir = Path(__file__).resolve().parents[2]
    log_path = proj_dir / LOG_DIR / "solbot.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s [%(process)d] [%(levelname)s] [%(filename)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S%z",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    logger = logging.getLogger(__name__)

    # 3. トレース用設定（agent_server.py と同様）。logger.exception() から mlflow のトレースID
    # を参照できるようにするため、常駐プロセスでも autolog を有効化する。
    if MLFLOW_EXPERIMENT_ID is not None:
        mlflow.set_experiment(experiment_id=MLFLOW_EXPERIMENT_ID)
    else:
        mlflow.set_experiment(experiment_name="agent-rag")
    # mlflow.openai.autolog()  # pyright: ignore[reportPrivateImportUsage]
    mlflow.gemini.autolog()  # pyright: ignore[reportPrivateImportUsage]
    mlflow.langchain.autolog(run_tracer_inline=True)  # pyright: ignore[reportPrivateImportUsage]

    async with AsyncExitStack() as stack:
        # 4. DB へ接続し、全エージェントで共有する context（サービス群）を構築する。
        store_conn = await stack.enter_async_context(
            PostgresStoreConnector(os.environ["AA_PG_CONNECTION_STRING"])
        )
        store_conn.connect()
        ctx = context.ContextRegistry.build(store_conn=store_conn, config=config)
        bot_ctx = cast(AgentBotContext, ctx)

        # 5. 共有サービスを、入力を受け付ける前に準備する。
        await bot_ctx["dispatcher_service"].setup(agent_ids)
        await bot_ctx["history_service"].setup()
        await bot_ctx["obsidian_retriever"].initialize()

        # 6. フローを初期化する。配線の全体像は次のとおり（6-1 から 6-3 の順に組み立てる）。
        # 6-1. 出力: 全エージェントの応答を書き出す LogWriter を、1 つ用意する。
        log_writer = workflow.LogWriter()

        # 6-2. 共有チャネル: 全 agent_id の予定を受ける DispatcherChannel を 1 つ作る。
        dispatcher_channel = DispatcherChannel(
            service=bot_ctx["dispatcher_service"],
            poll_interval_seconds=60.0,
            agent_ids=agent_ids,
        )

        # 6-3. mode ごとの構成: エージェントを組み立て、専用の DiscordChannel（トークンが無い
        # エージェントは Discord なし）、出力（LogWriter）、共有チャネルを配線する。
        discord_services = bot_ctx["discord_services"]
        stateful_agents: list[workflow.StatefulAgent]
        match mode:
            case "SAMPLE":
                sample = agents.get_agent("sample", "sample", ctx)
                if "sample" in discord_services:
                    discord_channel = DiscordChannel(service=discord_services["sample"])
                    workflow.BroadcastPipe(discord_channel, [sample])
                workflow.BroadcastPipe(dispatcher_channel, [sample])
                workflow.BroadcastPipe(sample, [log_writer])
                stateful_agents = [sample]
            case "MULTI":
                holo = agents.get_agent("holo", "holo", ctx)
                rune = agents.get_agent("rune", "rune", ctx)
                if "holo" in discord_services:
                    holo_channel = DiscordChannel(service=discord_services["holo"])
                    workflow.BroadcastPipe(holo_channel, [holo])
                if "rune" in discord_services:
                    rune_channel = DiscordChannel(service=discord_services["rune"])
                    workflow.BroadcastPipe(rune_channel, [rune])
                workflow.BroadcastPipe(dispatcher_channel, [holo, rune])
                workflow.BroadcastPipe(holo, [log_writer])
                workflow.BroadcastPipe(rune, [log_writer])
                stateful_agents = [holo, rune]

        # 7. フローを起動する。後始末は開始の直後に登録し、登録の逆順（Dispatcher、各エージェント、
        # Discord の順）に実行する。実行中の推論が終わってから、Discord と DB の接続を閉じる。
        logger.info(f"Start Assistant Agent Loop (mode: {mode}, agent_ids: {agent_ids})")

        # 7-1. Discord: 開始し、停止を登録する（最後に閉じる）。
        for discord_service in discord_services.values():
            discord_service.start()
            stack.push_async_callback(discord_service.stop)

        # 7-2. 各エージェント: 開始し、推論の終了待ちと停止を登録する（停止が先に実行される）。
        for stateful_agent in stateful_agents:
            stateful_agent.start()
            stack.push_async_callback(stateful_agent.wait_until_stopped)
            stack.callback(stateful_agent.stop)

        # 7-3. Dispatcher: 開始し、停止を登録する（最初に止める）。
        dispatcher_channel.start()
        stack.callback(dispatcher_channel.stop)

        # 8. 呼び出し側の処理が終わるまで起動したままにし、抜けるときに上記の後始末を実行する。
        yield [stateful_agent.agent for stateful_agent in stateful_agents]
