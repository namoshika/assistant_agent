import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from mlflow.types.agent import ChatAgentRequest, ChatAgentResponse
from pydantic import TypeAdapter

from assistant_agent import agent_bot
from assistant_agent.config import Mode
from assistant_agent.utils import mlflow, workflow
from assistant_agent.utils.serving import ChatCompletion

# fastapi run / mlflow が app を import して起動するため、sys.argv は fastapi CLI 等が
# 占有しておりカスタムオプションを混在させられない。そのため環境変数 AA_MODE 経由で
# 起動構成（SAMPLE、MULTI）を指定する。
MODE = TypeAdapter(Mode).validate_python(os.getenv("AA_MODE") or "SAMPLE")


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncGenerator[None]:
    async with agent_bot.init_harness(MODE) as agents:
        for agent in agents:
            _register(agent)

        yield


def _register(agent: workflow.Agent) -> None:
    """エージェントを model_id `assistant_{agent_id}` で Chat Completions へ登録する."""
    agent_wrapped = mlflow.ChatAgentAdapter(agent)

    @endpoint.regist(model_id=f"assistant_{agent.agent_id}")
    async def predict(req: ChatAgentRequest) -> ChatAgentResponse:
        return await agent_wrapped.predict(req.messages)


app = FastAPI(title="Agent Assistant", lifespan=_lifespan)
endpoint = ChatCompletion.bind(app)
