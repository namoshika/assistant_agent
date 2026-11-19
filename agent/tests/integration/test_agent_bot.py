import asyncio
import logging
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import HumanMessage
from pytest_mock import MockerFixture

from assistant_agent import agent_bot
from assistant_agent.services.dispatcher import Dispatch, DispatcherService


@pytest.mark.integration
async def test_amain_01(mocker: MockerFixture, caplog: pytest.LogCaptureFixture):
    """Agent が起動されることを確認.

    観点1: Dispatcher の指示で指定した文字列がエージェントの応答ログに含まれること
    観点2: init_harness() が返す Agent の invoke() が実グラフの応答を返すこと
    """
    # 試験準備
    agent_id = f"test-agent-{uuid.uuid4().hex[:8]}"
    expected_response = f"DISPATCH_OK_{uuid.uuid4().hex[:8]}"
    dispatch = Dispatch(
        dispatch_id="test-dispatch",
        agent_id=agent_id,
        prompt=f"最終応答に {expected_response} をそのまま含めてください。",
        interval_seconds=-1,
        run_at=datetime.now(ZoneInfo("Asia/Tokyo")),
    )
    pop_dispatch = mocker.patch.object(
        DispatcherService, "pop_dispatch", side_effect=[[dispatch], []]
    )
    caplog.set_level(logging.DEBUG, logger="assistant_agent.utils.workflow")

    # 試験実施
    async with agent_bot.init_harness("sample", agent_id) as agent:
        await asyncio.sleep(65)
        result = await asyncio.wait_for(
            asyncio.to_thread(
                agent.invoke,
                [HumanMessage(content="こんにちは。自己紹介してください。")],
            ),
            timeout=60,
        )

    # 結果検証
    # 観点1: Dispatcher の指示で指定した文字列がエージェントの応答ログに含まれること
    pop_dispatch.assert_called()
    assert any(
        expected_response in message
        for message in caplog.messages
        if message.startswith("Called agent (trace_id: ")
    )
    # 観点2: init_harness() が返す Agent の invoke() が実グラフの応答を返すこと
    assert result[-1].text
