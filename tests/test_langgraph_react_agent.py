from typing import get_type_hints

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.messages import (
    ToolMessage as LangChainToolMessage,
)
from langgraph.graph.message import add_messages

from tau2.agent.langgraph_react_agent import (
    LangGraphReActAgent,
    LangGraphReActAgentState,
    _deferred_langchain_tool,
    _TurnGraphState,
)
from tau2.data_model.message import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.domains.airline.environment import get_environment as get_airline_environment
from tau2.environment.tool import as_tool
from tau2.registry import registry


def lookup_order(order_id: str) -> str:
    """Look up one order.

    Args:
        order_id: The order identifier.
    """
    return order_id


class _FakeBoundModel:
    def __init__(self):
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_order",
                    "args": {"order_id": "O-1"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
            },
        )


class _MixedContentBoundModel(_FakeBoundModel):
    def invoke(self, messages):
        self.messages = messages
        return AIMessage(
            content="I will look that up.",
            tool_calls=[
                {
                    "name": "lookup_order",
                    "args": {"order_id": "O-1"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        )


class _FakeChatModel:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.bound_tools = None
        self.bound_model = _FakeBoundModel()
        self.__class__.instances.append(self)

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self.bound_model


class _MixedContentChatModel(_FakeChatModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bound_model = _MixedContentBoundModel()


def test_langgraph_react_agent_is_registered():
    assert registry.get_agent_factory("langgraph_react_agent") is not None


def test_graph_and_host_states_have_append_reducers():
    graph_annotation = get_type_hints(_TurnGraphState, include_extras=True)["messages"]
    host_annotation = get_type_hints(
        LangGraphReActAgentState,
        include_extras=True,
    )["messages"]

    assert graph_annotation.__metadata__ == (add_messages,)
    assert len(host_annotation.__metadata__) == 1


def test_tau2_tool_is_decorated_with_its_real_schema():
    tau_tool = as_tool(lookup_order)
    langchain_tool = _deferred_langchain_tool(tau_tool)

    schema = langchain_tool.args_schema.model_json_schema()

    assert langchain_tool.name == "lookup_order"
    assert schema["required"] == ["order_id"]
    assert schema["properties"]["order_id"]["type"] == "string"


def test_every_airline_tool_preserves_its_required_argument_schema():
    tau_tools = get_airline_environment().get_tools()

    assert {tool.name for tool in tau_tools} == {
        "book_reservation",
        "calculate",
        "cancel_reservation",
        "get_flight_status",
        "get_reservation_details",
        "get_user_details",
        "list_all_airports",
        "search_direct_flight",
        "search_onestop_flight",
        "send_certificate",
        "transfer_to_human_agents",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    }
    for tau_tool in tau_tools:
        expected = tau_tool.params.model_json_schema().get("required", [])
        actual = (
            _deferred_langchain_tool(tau_tool)
            .args_schema.model_json_schema()
            .get("required", [])
        )
        assert actual == expected, tau_tool.name


def test_graph_binds_tools_and_returns_tool_call(monkeypatch):
    _FakeChatModel.instances.clear()
    monkeypatch.setattr(
        "tau2.agent.langgraph_react_agent.ChatOpenAI",
        _FakeChatModel,
    )
    monkeypatch.setattr(
        "tau2.agent.langgraph_react_agent._estimate_cost",
        lambda model, usage: 0.01,
    )
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://provider.example/v1")

    agent = LangGraphReActAgent(
        tools=[as_tool(lookup_order)],
        domain_policy="Use order tools to serve the customer.",
        llm="openai/test-model",
        llm_args={"temperature": 0.0},
    )
    state = agent.get_init_state()

    response, state = agent.generate_next_message(
        UserMessage(role="user", content="Check order O-1."),
        state,
    )

    model = _FakeChatModel.instances[0]
    assert [item.name for item in model.bound_tools] == ["lookup_order"]
    assert isinstance(model.bound_model.messages[0], SystemMessage)
    assert isinstance(model.bound_model.messages[1], HumanMessage)
    assert response.content is None
    assert response.tool_calls[0].name == "lookup_order"
    assert response.tool_calls[0].arguments == {"order_id": "O-1"}
    assert response.cost == 0.01
    assert state.messages[-1] == response


def test_host_message_keeps_tool_action_atomic(monkeypatch):
    monkeypatch.setattr(
        "tau2.agent.langgraph_react_agent.ChatOpenAI",
        _MixedContentChatModel,
    )
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    agent = LangGraphReActAgent(
        tools=[as_tool(lookup_order)],
        domain_policy="Use order tools.",
        llm="openai/test-model",
    )

    response, _ = agent.generate_next_message(
        UserMessage(role="user", content="Check order O-1."),
        agent.get_init_state(),
    )

    assert response.content is None
    assert response.tool_calls[0].name == "lookup_order"


def test_tool_observation_is_returned_to_the_bound_model(monkeypatch):
    _FakeChatModel.instances.clear()
    monkeypatch.setattr(
        "tau2.agent.langgraph_react_agent.ChatOpenAI",
        _FakeChatModel,
    )
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    agent = LangGraphReActAgent(
        tools=[as_tool(lookup_order)],
        domain_policy="Use order tools to serve the customer.",
        llm="openai/test-model",
    )
    state = agent.get_init_state(
        message_history=[
            UserMessage(role="user", content="Check order O-1."),
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="lookup_order",
                        arguments={"order_id": "O-1"},
                    )
                ],
            ),
        ]
    )

    agent.generate_next_message(
        ToolMessage(
            id="call-1",
            role="tool",
            content='{"status":"shipped"}',
        ),
        state,
    )

    messages = _FakeChatModel.instances[0].bound_model.messages
    assert isinstance(messages[-1], LangChainToolMessage)
    assert messages[-1].tool_call_id == "call-1"
