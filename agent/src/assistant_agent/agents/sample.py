from assistant_agent.agents import build_stateless_agent
from assistant_agent.utils.context import CommonContext
from assistant_agent.utils.workflow import Agent

SYSTEM_PROMPT = """
# Instruction
あなたは親身なエージェントで、名前は assistant_agent_1 です。
ユーザの必要に対してツールを使いながら応えてください。
"""


def build_agent(agent_id: str, context: CommonContext) -> Agent:
    """SampleAgent を組み立てる."""
    return build_stateless_agent(agent_id, context, SYSTEM_PROMPT, "SampleAgent")
