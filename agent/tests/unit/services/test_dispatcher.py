import asyncio
import itertools
from datetime import UTC, datetime
from unittest.mock import MagicMock

from assistant_agent.services.dispatcher import (
    DISPATCHER_CHANNEL_DESCRIPTION,
    Dispatch,
    DispatcherChannel,
    DispatcherService,
)
from assistant_agent.utils.absclass import AgentInvocation, Receiver


class TestDispatch:
    def test_to_str_01(self):
        """to_str() が予定を LLM 向けの Markdown テキストへ整形することを確認.

        観点1: to_str(True) を実行し、各メンバの値が文字列化した結果に含まれること
        観点2: to_str(False) を実行し、prompt が100文字に切り詰められ "..." が付与されること
        """
        # 試験準備
        long_content = "あ" * 150
        run_at = datetime(2026, 7, 30, 9, 0, 0, tzinfo=UTC)
        dispatch = Dispatch(
            dispatch_id="dispatch-1",
            agent_id="test-agent",
            prompt=long_content,
            interval_seconds=30,
            run_at=run_at,
        )

        # 試験実施
        text = dispatch.to_str(True)

        # 結果検証
        # 観点1
        assert "dispatch-1" in text
        assert "every 30s" in text
        assert "2026-07-30T18:00:00+09:00" in text
        assert long_content in text

        # 試験実施
        text_truncated = dispatch.to_str(False)

        # 結果検証
        # 観点2
        assert long_content not in text_truncated
        assert long_content[:100] + "..." in text_truncated


class TestDispatcherChannel:
    async def test_emit_01(self):
        """単発予定登録後、start() で emit() されることを確認.

        観点1: 単発予定（invoke() 等）を登録した DispatcherService を渡して start() すると、
          登録した prompt とチャネルの情報（channel、final_response、description）を
          content に持つ AgentInvocation が emit() されること
        観点2: emit される AgentInvocation の context["request_id"] が空でない文字列であること
        観点3: emit される AgentInvocation の context["agent_id"] が登録した Dispatch.agent_id と
          一致すること
        観点4: service.pop_dispatch() が、コンストラクタで渡した agent_ids を引数に呼ばれること
        """
        # 試験準備
        received = MagicMock(spec=Receiver)
        service = MagicMock(spec=DispatcherService)
        dispatch = Dispatch(
            dispatch_id="dispatch-1",
            agent_id="agent-a",
            prompt="test",
            interval_seconds=DispatcherService.ONE_SHOT,
            run_at=datetime.now(UTC),
        )
        service.pop_dispatch.side_effect = itertools.chain([[dispatch]], itertools.repeat([]))
        channel = DispatcherChannel(
            service=service, poll_interval_seconds=0.01, agent_ids=["agent-a"]
        )
        channel.receiver = received

        # 試験実施
        channel.start()
        await asyncio.sleep(0.05)
        channel.stop()

        # 結果検証
        # 観点1
        received.on_received.assert_called_once()
        emitted: AgentInvocation = received.on_received.call_args[0][0]
        content = emitted["input"]["messages"][-1].content
        assert "test" in content
        assert "channel: dispatcher" in content
        assert "final_response: RESPONSE_ACTIVITY_LOG" in content
        assert f"description: {DISPATCHER_CHANNEL_DESCRIPTION}" in content
        # 観点2
        assert isinstance(emitted["context"]["request_id"], str)  # pyright: ignore[reportTypedDictNotRequiredAccess]
        assert emitted["context"]["request_id"] != ""  # pyright: ignore[reportTypedDictNotRequiredAccess]
        # 観点3
        assert emitted["context"]["agent_id"] == "agent-a"  # pyright: ignore[reportTypedDictNotRequiredAccess]
        # 観点4
        assert service.pop_dispatch.call_args[0][1] == ["agent-a"]

    async def test_emit_02(self):
        """繰り返し予定が stop() まで複数回 emit() されることを確認.

        観点1: 一定間隔予定は stop() するまで繰り返し emit() されること
        観点2: 各回に emit() される AgentInvocation が別インスタンスであること
        観点3: 複数回 emit された AgentInvocation の context["request_id"] が毎回異なる値であること
        """
        # 試験準備
        received = MagicMock(spec=Receiver)
        service = MagicMock(spec=DispatcherService)
        dispatch = Dispatch(
            dispatch_id="dispatch-1",
            agent_id="agent-a",
            prompt="test",
            interval_seconds=1,
            run_at=datetime.now(UTC),
        )
        service.pop_dispatch.return_value = [dispatch]
        channel = DispatcherChannel(
            service=service, poll_interval_seconds=0.02, agent_ids=["agent-a"]
        )
        channel.receiver = received

        # 試験実施
        channel.start()
        await asyncio.sleep(0.1)
        channel.stop()

        # 結果検証
        # 観点1
        assert received.on_received.call_count >= 2
        # 観点2
        emitted_1 = received.on_received.call_args_list[0][0][0]
        emitted_2 = received.on_received.call_args_list[1][0][0]
        assert emitted_1 is not emitted_2
        # 観点3
        assert emitted_1["context"]["request_id"] != emitted_2["context"]["request_id"]

    async def test_emit_03(self):
        """配信先の例外発生時もポーリングが継続することを確認.

        観点1: 配信先の on_received() が例外を送出してもポーリングループが継続し後続の予定が
          発火すること
        観点2: 例外を送出した単発予定が再発火しないこと
        """
        # 試験準備
        received = MagicMock(spec=Receiver)
        received.on_received.side_effect = [RuntimeError("boom"), None]
        service = MagicMock(spec=DispatcherService)
        dispatches = [
            Dispatch(
                dispatch_id=f"dispatch-{i}",
                agent_id="agent-a",
                prompt="test",
                interval_seconds=DispatcherService.ONE_SHOT,
                run_at=datetime.now(UTC),
            )
            for i in range(2)
        ]
        service.pop_dispatch.side_effect = itertools.chain([dispatches], itertools.repeat([]))
        channel = DispatcherChannel(
            service=service, poll_interval_seconds=0.01, agent_ids=["agent-a"]
        )
        channel.receiver = received

        # 試験実施
        channel.start()
        await asyncio.sleep(0.05)
        channel.stop()

        # 結果検証
        # 観点1
        assert received.on_received.call_count == 2
        # 観点2
        await asyncio.sleep(0.05)
        assert received.on_received.call_count == 2

    async def test_start_01(self):
        """stop() 後は新規の emit() が発生しないことを確認.

        観点1: stop() を呼んだ後は emit() の呼び出し回数が増えないこと
        """
        # 試験準備
        received = MagicMock(spec=Receiver)
        service = MagicMock(spec=DispatcherService)
        dispatch = Dispatch(
            dispatch_id="dispatch-1",
            agent_id="agent-a",
            prompt="test",
            interval_seconds=1,
            run_at=datetime.now(UTC),
        )
        service.pop_dispatch.return_value = [dispatch]
        channel = DispatcherChannel(
            service=service, poll_interval_seconds=0.01, agent_ids=["agent-a"]
        )
        channel.receiver = received

        # 試験実施
        channel.start()
        await asyncio.sleep(0.03)
        channel.stop()
        count_after_stop = received.on_received.call_count
        await asyncio.sleep(0.05)

        # 結果検証
        # 観点1
        assert received.on_received.call_count == count_after_stop
