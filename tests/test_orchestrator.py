from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app import orchestrator
from app.orchestrator import _answer, _classify_question


def test_answer_extracts_text_blocks_from_model_response(monkeypatch):
    class BlockContentModel:
        async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
            assert messages
            return AIMessage(
                content=[
                    {"type": "text", "text": "Hello! I can help you look"},
                    {
                        "type": "text",
                        "text": " up orders.",
                        "extras": {"signature": "ignored metadata"},
                    },
                ]
            )

    monkeypatch.setattr(orchestrator, "model_factory", BlockContentModel)
    result = asyncio.run(_answer({"messages": [HumanMessage(content="Hi")]}))

    assert result["response"] == "Hello! I can help you look up orders."


def test_refund_request_with_order_id_before_reason_is_classified_correctly():
    question = (
        "Order Id of Omar Ali is 1047 Reason for refund is He cancelled the order"
    )

    assert _classify_question(question) == (
        "proposal",
        "lookup_order",
        {"id": "1047", "action": "refund"},
    )


def test_cancelled_order_does_not_create_a_refund_proposal():
    result = asyncio.run(
        _answer(
            {
                "intent": "proposal",
                "arguments": {"id": "1047", "action": "refund"},
                "tool_result": {
                    "data": {
                        "id": "1047",
                        "customer_name": "Omar Ali",
                        "merchant": "merchant-a",
                        "status": "CANCELLED",
                        "total": 12.50,
                    }
                },
                "messages": [HumanMessage(content="refund order 1047")],
            }
        )
    )

    assert result["proposal"] is None
    assert "cannot be refunded while it is CANCELLED" in result["response"]
