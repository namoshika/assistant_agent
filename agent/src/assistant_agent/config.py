from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["SAMPLE", "MULTI"]
AgentId = Annotated[str, Field(pattern=r"^[0-9a-z]+$")]


class Config(BaseModel):
    """起動構成とエージェントごとの設定値.

    Attributes:
        mode: 起動構成。
        agents: agent_id をキーとする、エージェントごとの設定値。agent_id は環境変数名
            `AA_DISCORD_TOKEN_{AGENT_ID}` に使うため、小文字英数字のみとする。
    """

    model_config = ConfigDict(extra="forbid")

    mode: Mode
    agents: dict[AgentId, dict[str, Any]] = Field(min_length=1)
