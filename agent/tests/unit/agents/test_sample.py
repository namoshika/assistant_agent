from langchain_core.messages import HumanMessage
from pytest_mock import MockerFixture

from assistant_agent.agents import sample
from tests.helpers import fake_chat_model


async def test_build_agent_01(mocker: MockerFixture) -> None:
    """build_agent() が返す Agent が渡したメッセージに応答すること."""
    # 試験準備
    mocker.patch(
        "assistant_agent.agents.init_chat_model", return_value=fake_chat_model("こんにちは。")
    )
    agent = sample.build_agent("sample", {})

    # 試験実施
    result = await agent.ainvoke([HumanMessage("こんにちは")])

    # 結果検証
    assert result[-1].text == "こんにちは。"
