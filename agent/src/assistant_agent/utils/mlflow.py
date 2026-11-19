from collections.abc import Generator
from typing import Any
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    convert_to_messages,
)
from langgraph.graph.state import CompiledStateGraph
from mlflow.pyfunc.model import ChatAgent, ResponsesAgent
from mlflow.types.agent import (
    ChatAgentMessage,
    ChatAgentResponse,
    ChatContext,
)
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    to_chat_completions_input,
)

from assistant_agent.utils.context import CommonContext
from assistant_agent.utils.workflow import Agent


class LangGraphResponsesAgent(ResponsesAgent):
    def __init__(self, agent: CompiledStateGraph[Any, Any, Any, Any], context: CommonContext):
        """Construct LangGraphResponsesAgent."""
        self._agent = agent
        self._context = context

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """エージェントの推論結果を返す."""
        outputs = [
            event.item  # pyright: ignore[reportAttributeAccessIssue]
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]
        return ResponsesAgentResponse(output=outputs, custom_outputs=request.custom_inputs)

    def predict_stream(
        self, request: ResponsesAgentRequest
    ) -> Generator[ResponsesAgentStreamEvent]:
        """エージェントの推論結果 (Streaming) を返す."""
        cc_msgs = to_chat_completions_input(
            request.input  # pyright: ignore[reportArgumentType]
        )
        for mode, chunk in self._agent.stream(
            {"messages": cc_msgs},
            {"recursion_limit": 100},
            context=self._context,
            # 暫定対処 (ADR-009):
            # "messages" を含めると StreamMessagesHandler (_StreamingCallbackHandler) が
            # 登録され LLM がストリーミングモードになり、on_llm_new_token が content_blocks
            # (list[dict]) を OTel スパン属性に渡すことで警告が大量発生する。
            # mlflow バグ修正後に ["updates", "messages"] へ戻すこと。
            stream_mode=["updates"],
        ):
            if mode == "updates":
                for chunk_state in chunk.values():  # pyright: ignore[reportAttributeAccessIssue]
                    chunk_msgs = chunk_state.get("messages", [])
                    for chunk_msg in chunk_msgs:
                        if isinstance(chunk_msg, AIMessage):
                            # 暫定対処:
                            # mlflow の output_to_responses_items_stream() が内部で呼び出す
                            # create_text_output_item() がコンテンツとして文字列のみを想定しており、
                            # LLM から来る配列が渡す事が不可能であるため、配列内の文字列を連結して
                            # 一つの文字列にして使う
                            chunk_msg.content = "".join(
                                [
                                    item["text"]
                                    for item in chunk_msg.content_blocks
                                    if item["type"] == "text"
                                ]
                            )
                        yield from self.output_to_responses_items_stream(chunk_msgs)

            elif mode == "messages":
                # テキストチャンクのみ出力。他は update 側と重複するため除去
                chunk_msg, _ = chunk
                if isinstance(chunk_msg, AIMessageChunk):
                    # 暫定対処:
                    # mlflow の output_to_responses_items_stream() が内部で呼び出す
                    # create_text_output_item() がコンテンツとして文字列のみを想定しており、
                    # LLM から来る配列が渡す事が不可能であるため、配列内の文字列を連結して
                    # 一つの文字列にして使う
                    chunk_msg.content = "".join(
                        [
                            item["text"]
                            for item in chunk_msg.content_blocks
                            if item["type"] == "text"
                        ]
                    )
                    content = chunk_msg.content
                    if content is None:
                        continue
                    yield ResponsesAgentStreamEvent(
                        **self.create_text_delta(
                            delta=content,
                            item_id=chunk_msg.id,  # pyright: ignore[reportArgumentType]
                        ),
                    )
            else:
                raise ValueError(f"Unknown mode: {mode}")


class ChatAgentAdapter(ChatAgent):
    """Agent の最終応答を MLflow の ChatAgentResponse に変換する."""

    def __init__(self, agent: Agent) -> None:
        """応答の生成に使う Agent を保持する."""
        self._agent = agent

    def predict(
        self,
        messages: list[ChatAgentMessage],
        context: ChatContext | None = None,
        custom_inputs: dict[str, Any] | None = None,
    ) -> ChatAgentResponse:
        """入力を変換し、最終応答の本文だけを返す."""
        inputs = convert_to_messages(self._convert_messages_to_dict(messages))
        response = self._agent.invoke(inputs)[-1]

        return ChatAgentResponse(
            messages=[
                ChatAgentMessage(
                    id=response.id or str(uuid4()), role="assistant", content=response.text
                )
            ]
        )
