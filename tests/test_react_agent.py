from typing import get_type_hints

from tau2.agent.react_agent import ReActAgent, ReActAgentState, add_messages
from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.environment.tool import as_tool
from tau2.registry import registry


def _lookup_order(order_id: str) -> str:
    """Look up one order.

    Args:
        order_id: The order identifier.
    """
    return order_id


def test_react_agent_is_registered():
    assert registry.get_agent_factory("react_agent") is not None


def test_message_state_has_an_append_reducer():
    annotation = get_type_hints(ReActAgentState, include_extras=True)["messages"]

    assert annotation.__metadata__ == (add_messages,)

    first = UserMessage(role="user", content="First")
    second = AssistantMessage(role="assistant", content="Second")
    original = [first]

    combined = add_messages(original, [second])

    assert original == [first]
    assert combined == [first, second]


def test_system_prompt_includes_policy_and_missing_argument_guard():
    agent = ReActAgent(
        tools=[as_tool(_lookup_order)],
        domain_policy="Authenticate the customer before reading an order.",
        llm="test-model",
    )

    prompt = agent.system_prompt
    compact_prompt = " ".join(prompt.lower().split())

    assert "Authenticate the customer before reading an order." in prompt
    assert "every required argument" in prompt
    assert "ask the user a concise question" in compact_prompt
    assert "Never invent identifiers" in prompt


def test_each_turn_thinks_without_tools_then_acts_with_tools(monkeypatch):
    calls = []

    def fake_generate(*, model, tools, messages, call_name, **kwargs):
        calls.append(
            {
                "model": model,
                "tools": tools,
                "messages": messages,
                "call_name": call_name,
                "kwargs": kwargs,
            }
        )
        if call_name == "react_think":
            return AssistantMessage(
                role="assistant",
                content="The order id is missing, so ask the user for it.",
            )
        return AssistantMessage(
            role="assistant",
            content="What is the order ID?",
        )

    monkeypatch.setattr("tau2.agent.react_agent.generate", fake_generate)
    tool = as_tool(_lookup_order)
    agent = ReActAgent(
        tools=[tool],
        domain_policy="Authenticate first.",
        llm="test-model",
        llm_args={"temperature": 0.0},
    )
    state = agent.get_init_state()

    response, state = agent.generate_next_message(
        UserMessage(role="user", content="Please check my order."),
        state,
    )

    assert response.content == "What is the order ID?"
    assert [call["call_name"] for call in calls] == ["react_think", "react_act"]
    assert calls[0]["tools"] == []
    assert calls[1]["tools"] == [tool]
    assert calls[0]["kwargs"] == {"temperature": 0.0}
    assert len(state.messages) == 2
    assert state.messages[0].content == "Please check my order."
    assert state.messages[1] == response
    assert all(
        message.content != "The order id is missing, so ask the user for it."
        for message in state.messages
    )
