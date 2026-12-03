"""LangGraph ReAct agent with model-bound environment tool schemas."""

import os
import time
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
)
from langchain_core.messages import (
    SystemMessage as LangChainSystemMessage,
)
from langchain_core.messages import (
    ToolMessage as LangChainToolMessage,
)
from langchain_core.tools import BaseTool as LangChainTool
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from litellm import cost_per_token
from pydantic import BaseModel

from tau2.agent.airline_guardrails import AirlineGuardrails
from tau2.agent.base.llm_config import LLMConfigMixin
from tau2.agent.base_agent import (
    HalfDuplexAgent,
    ValidAgentInputMessage,
    is_valid_agent_history_message,
)
from tau2.agent.react_agent import (
    AGENT_INSTRUCTION,
    SYSTEM_PROMPT,
)
from tau2.agent.react_agent import (
    add_messages as append_tau_messages,
)
from tau2.config import DEFAULT_MAX_RETRIES
from tau2.data_model.message import (
    APICompatibleMessage,
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool


class _TurnGraphState(TypedDict):
    """LangGraph state whose reducer preserves the complete message history."""

    messages: Annotated[list[AnyMessage], add_messages]


class LangGraphReActAgentState(BaseModel):
    """Persistent Tau2 conversation state owned by the benchmark orchestrator."""

    system_messages: list[SystemMessage]
    messages: Annotated[list[APICompatibleMessage], append_tau_messages]


def _deferred_langchain_tool(tau_tool: Tool) -> LangChainTool:
    """Expose a Tau2 tool schema to LangChain without executing it locally."""

    description = tau_tool.short_desc
    if tau_tool.long_desc:
        description = f"{description}\n\n{tau_tool.long_desc}"
    description = description or tau_tool.name

    @tool(
        tau_tool.name,
        args_schema=tau_tool.params,
        description=description,
    )
    def deferred_tool(**kwargs):
        """Return a tool request to the Tau2 orchestrator."""
        raise RuntimeError(
            "LangGraph must not execute Tau2 environment tools locally. "
            "Return the tool call to the Tau2 orchestrator instead."
        )

    return deferred_tool


def _to_langchain_message(
    message: APICompatibleMessage,
    tool_note: Optional[str] = None,
) -> BaseMessage:
    """Convert one Tau2 message into its LangChain equivalent."""

    if isinstance(message, SystemMessage):
        return LangChainSystemMessage(content=message.content or "")
    if isinstance(message, UserMessage):
        return HumanMessage(content=message.content or "")
    if isinstance(message, ToolMessage):
        content = message.content or ""
        if tool_note:
            content = f"{content}\n\n<deterministic_analysis>\n{tool_note}\n</deterministic_analysis>"
        return LangChainToolMessage(
            content=content,
            tool_call_id=message.id,
            status="error" if message.error else "success",
        )
    if isinstance(message, AssistantMessage):
        tool_calls = [
            {
                "name": call.name,
                "args": call.arguments,
                "id": call.id,
                "type": "tool_call",
            }
            for call in (message.tool_calls or [])
        ]
        return AIMessage(content=message.content or "", tool_calls=tool_calls)
    raise TypeError(f"Unsupported Tau2 message type: {type(message)!r}")


def _usage_from_message(message: AIMessage) -> Optional[dict]:
    """Extract Tau2-compatible token usage from a LangChain response."""

    if message.usage_metadata:
        return {
            "prompt_tokens": message.usage_metadata.get("input_tokens", 0),
            "completion_tokens": message.usage_metadata.get("output_tokens", 0),
        }
    token_usage = message.response_metadata.get("token_usage")
    if token_usage:
        return {
            "prompt_tokens": token_usage.get("prompt_tokens", 0),
            "completion_tokens": token_usage.get("completion_tokens", 0),
        }
    return None


def _estimate_cost(model: str, usage: Optional[dict]) -> float:
    """Estimate message cost using the same LiteLLM price table as Tau2."""

    if usage is None:
        return 0.0
    try:
        prompt_cost, completion_cost = cost_per_token(
            model=model,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
        )
    except Exception:
        return 0.0
    return prompt_cost + completion_cost


def _add_usage(total: Optional[dict], update: Optional[dict]) -> Optional[dict]:
    """Accumulate token usage across deterministic correction retries."""

    if update is None:
        return total
    if total is None:
        return dict(update)
    return {
        "prompt_tokens": total.get("prompt_tokens", 0) + update.get("prompt_tokens", 0),
        "completion_tokens": total.get("completion_tokens", 0)
        + update.get("completion_tokens", 0),
    }


class LangGraphReActAgent(
    LLMConfigMixin,
    HalfDuplexAgent[LangGraphReActAgentState],
):
    """A Tau2-compatible LangGraph agent with tools bound to every model call."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
    ):
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
        )
        self.langchain_tools = [_deferred_langchain_tool(item) for item in tools]
        self._model_with_tools = self._build_model().bind_tools(self.langchain_tools)
        tool_names = {item.name for item in tools}
        self._airline_guardrails = (
            AirlineGuardrails() if AirlineGuardrails.supports(tool_names) else None
        )

        graph = StateGraph(_TurnGraphState)
        graph.add_node("agent", self._model_node)
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)
        self.graph = graph.compile(name="tau2_langgraph_react_agent")

    @property
    def system_prompt(self) -> str:
        """Return the shared ReAct instruction and official domain policy."""

        return SYSTEM_PROMPT.format(
            agent_instruction=AGENT_INSTRUCTION,
            domain_policy=self.domain_policy,
        )

    def _build_model(self) -> ChatOpenAI:
        """Build an OpenAI-compatible chat model from the course environment."""

        model_name = self.llm.removeprefix("openai/")
        base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE")
        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")

        kwargs = {
            "temperature": self.llm_args.get("temperature", 0.0),
            "max_retries": self.llm_args.get("num_retries", DEFAULT_MAX_RETRIES),
        }
        optional_names = {
            "frequency_penalty",
            "max_completion_tokens",
            "presence_penalty",
            "reasoning_effort",
            "seed",
            "top_p",
        }
        for name in optional_names:
            if name in self.llm_args:
                kwargs[name] = self.llm_args[name]
        if base_url:
            kwargs.pop("seed", None)

        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            **kwargs,
        )

    def set_seed(self, seed: int):
        """Refresh the bound model after Tau2 assigns a simulation seed."""

        super().set_seed(seed)
        self._model_with_tools = self._build_model().bind_tools(self.langchain_tools)

    def _model_node(self, state: _TurnGraphState) -> dict:
        """Run one tool-aware model decision without executing requested tools."""

        response = self._model_with_tools.invoke(state["messages"])
        if not isinstance(response, AIMessage):
            raise TypeError(f"Expected AIMessage, got {type(response)!r}")
        return {"messages": [response]}

    def get_init_state(
        self,
        message_history: Optional[list[Message]] = None,
    ) -> LangGraphReActAgentState:
        """Initialize a policy-grounded Tau2 conversation state."""

        history = list(message_history) if message_history else []
        if not all(is_valid_agent_history_message(message) for message in history):
            raise ValueError(
                "Message history must contain only valid user, assistant, or "
                "assistant-requested tool messages."
            )
        return LangGraphReActAgentState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=history,
        )

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: LangGraphReActAgentState,
    ) -> tuple[AssistantMessage, LangGraphReActAgentState]:
        """Choose one text response or tool call through the compiled graph."""

        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("LangGraphReActAgent supports text input only.")
        incoming = (
            list(message.tool_messages)
            if isinstance(message, MultiToolMessage)
            else [message]
        )
        state.messages = append_tau_messages(state.messages, incoming)

        context = None
        tool_notes = {}
        if self._airline_guardrails is not None:
            context, tool_notes = self._airline_guardrails.build_context(state.messages)
        langchain_messages = [
            _to_langchain_message(
                item,
                tool_notes.get(item.id) if isinstance(item, ToolMessage) else None,
            )
            for item in [*state.system_messages, *state.messages]
        ]
        started = time.perf_counter()
        total_usage = None
        total_cost = 0.0
        guardrail_rejections = []
        for attempt in range(3):
            result = self.graph.invoke({"messages": langchain_messages})
            model_message = result["messages"][-1]
            if not isinstance(model_message, AIMessage):
                raise TypeError(
                    f"Expected final AIMessage, got {type(model_message)!r}"
                )
            usage = _usage_from_message(model_message)
            total_usage = _add_usage(total_usage, usage)
            total_cost += _estimate_cost(self.llm, usage)
            if model_message.invalid_tool_calls:
                raise ValueError(
                    "Model returned invalid tool calls: "
                    f"{model_message.invalid_tool_calls}"
                )
            issue = None
            if self._airline_guardrails is not None and context is not None:
                issue = self._airline_guardrails.validate(
                    model_message.tool_calls,
                    context,
                    state.messages,
                )
            if issue is None:
                break
            guardrail_rejections.append(issue)
            langchain_messages.append(
                LangChainSystemMessage(
                    content=(
                        "A deterministic preflight validator rejected the proposed "
                        "write before execution. No environment tool was called and "
                        "you must not claim success. Correct the next action using "
                        "the recorded observations. If facts are missing, call the "
                        f"narrowest read/search tool first.\n\nReason: {issue}"
                    )
                )
            )
        else:
            model_message = AIMessage(
                content=(
                    "I need to verify the itinerary or pricing details before I can "
                    "safely complete that operation."
                )
            )
        elapsed = time.perf_counter() - started
        tool_calls = [
            ToolCall(
                id=call.get("id") or "",
                name=call["name"],
                arguments=call["args"],
            )
            for call in model_message.tool_calls
        ]
        content = model_message.text if not tool_calls else None
        raw_data = model_message.model_dump(mode="json")
        if guardrail_rejections:
            raw_data["deterministic_guardrail_rejections"] = guardrail_rejections
        response = AssistantMessage(
            role="assistant",
            content=content or None,
            tool_calls=tool_calls or None,
            cost=total_cost,
            usage=total_usage,
            raw_data=raw_data,
            generation_time_seconds=elapsed,
        )
        response.validate()
        state.messages = append_tau_messages(state.messages, [response])
        return response, state


def create_langgraph_react_agent(tools, domain_policy, **kwargs):
    """Create the Tau2-compatible LangGraph ReAct agent."""

    return LangGraphReActAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )
