import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from mlflow.types.agent import ChatAgentRequest, ChatAgentResponse

from assistant_agent import agent_bot
from assistant_agent.utils import mlflow
from assistant_agent.utils.serving import ChatCompletion

# fastapi run / mlflow が app を import して起動するため、sys.argv は fastapi CLI 等が
# 占有しておりカスタムオプションを混在させられない。そのため環境変数経由でエージェントを指定する。
AGENT_MODULE = os.getenv("AA_AGENT_MODULE", "sample")
OVERWRITE_AGENT_ID = os.getenv("AA_OVERWRITE_AGENT_ID")


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncGenerator[None]:
    async with agent_bot.init_harness(AGENT_MODULE, OVERWRITE_AGENT_ID) as agent:
        agent_wrapped = mlflow.ChatAgentAdapter(agent)

        @endpoint.regist(model_id=f"assistant_{AGENT_MODULE}")
        def predict(req: ChatAgentRequest) -> ChatAgentResponse:
            return agent_wrapped.predict(req.messages)

        yield


app = FastAPI(title="Agent Assistant", lifespan=_lifespan)
endpoint = ChatCompletion.bind(app)
