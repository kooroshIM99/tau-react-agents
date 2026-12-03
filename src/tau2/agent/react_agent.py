"""Minimal two-phase ReAct agent for text customer-service evaluations."""

from typing import Annotated, Optional

from loguru import logger
from pydantic import BaseModel

from tau2.agent.base.llm_config import LLMConfigMixin
from tau2.agent.base_agent import (
    HalfDuplexAgent,
    ValidAgentInputMessage,
    is_valid_agent_history_message,
)
from tau2.data_model.message import (
    APICompatibleMessage,
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.llm_utils import generate

AGENT_INSTRUCTION = """
You are a customer-service agent operating in a Think -> Action -> Observe loop.

At every turn:
1. THINK privately about the user's goal, the conversation, the latest tool
   observations, and the company policy.
2. ACTION: either send one message to the user or make one tool call. Never do
   both in the same turn.
3. OBSERVE: treat the next tool result as evidence, then reconsider the task.

Tool and information rules:
- The provided callable tools are your only interface to company data and
  operations that you can perform directly.
- Distinguish those assistant-callable tools from user-device checks and
  actions described in the company policy. When the policy provides a relevant
  user-device step, ask the user to perform it and report the observation.
- A policy-supported user-device step is not out of scope merely because it is
  absent from your callable tools.
- Before calling a tool, verify that every required argument is known from the
  conversation or a tool observation.
- If a required argument is missing or ambiguous, do not call the tool. Ask the
  user a concise question that requests the missing information, then wait for
  their answer.
- Never invent identifiers, argument values, user facts, tool results, or
  successful operations.
- Never claim that a lookup, tool, or operation is unavailable or failed unless
  an actual tool-error observation provides that evidence.
- A successful-looking tool call is not evidence until its observation arrives.
- If a tool returns an error, do not claim success. Use the observation to ask
  for corrected information or choose a different valid next action.
- Do not repeat an identical tool call unless a new observation or user answer
  makes that retry necessary.
- After a write observation, verify the requested outcome with the narrowest
  relevant read when the available tools and policy support one. If the write
  observation itself unambiguously confirms the final state, stop.
- Before transferring, exhaust the applicable policy-supported diagnostics and
  remedies, including steps the user can perform on their device. Transfer only
  when no applicable path remains or the remaining steps cannot be performed.

Always follow the company policy below, including authentication, confirmation,
eligibility, and communication requirements.
""".strip()

SYSTEM_PROMPT = """
<instructions>
{agent_instruction}
</instructions>
<policy>
{domain_policy}
</policy>
""".strip()

THINK_PROMPT = """
Think privately and concisely about the next step.

Check:
- What does the user want?
- Which policy requirements apply right now?
- What facts and tool observations are already available?
- Does the policy describe a relevant user-device check or action that has not
  been tried yet?
- If a tool is needed, are all of its required arguments known and unambiguous?
- Should the next action be a tool call, a request for missing information, a
  policy-compliant explanation, or a final response?
- If considering transfer, have all applicable assistant and user-device paths
  in the policy been exhausted or shown to be impossible?

Return only the private reasoning for the action phase.
""".strip()

ACT_PROMPT = """
Take exactly one next action based on the private reasoning below.

- Call one provided tool only when every required argument is known.
- If any required argument is missing or ambiguous, do not call a tool; ask the
  user one concise question for the missing information.
- If the next policy-supported step is a user-device check or action, ask the
  user to perform that exact step and report the result.
- Otherwise, send the appropriate policy-compliant response to the user.
- Do not reveal or summarize the private reasoning.

<private_reasoning>
{reasoning}
</private_reasoning>
""".strip()


def add_messages(
    current: list[APICompatibleMessage],
    updates: list[APICompatibleMessage],
) -> list[APICompatibleMessage]:
    """Append conversation messages without mutating the previous list."""
    return [*current, *updates]


class ReActAgentState(BaseModel):
    """Conversation state; private reasoning is deliberately not persisted."""

    system_messages: list[SystemMessage]
    messages: Annotated[list[APICompatibleMessage], add_messages]


class ReActAgent(LLMConfigMixin, HalfDuplexAgent[ReActAgentState]):
    """A baseline agent with separate Think and Action model calls."""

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

    @property
    def system_prompt(self) -> str:
        """Return the baseline instructions plus the official domain policy."""
        return SYSTEM_PROMPT.format(
            agent_instruction=AGENT_INSTRUCTION,
            domain_policy=self.domain_policy,
        )

    def get_init_state(
        self, message_history: Optional[list[Message]] = None
    ) -> ReActAgentState:
        """Initialize a policy-grounded conversation state."""
        history = list(message_history) if message_history else []
        if not all(is_valid_agent_history_message(message) for message in history):
            raise ValueError(
                "Message history must contain only valid user, assistant, or "
                "assistant-requested tool messages."
            )
        return ReActAgentState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=add_messages([], history),
        )

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: ReActAgentState,
    ) -> tuple[AssistantMessage, ReActAgentState]:
        """Consume a user/tool observation, think privately, then act once."""
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("ReActAgent supports text input only.")
        if isinstance(message, MultiToolMessage):
            incoming = list(message.tool_messages)
        else:
            incoming = [message]
        state.messages = add_messages(state.messages, incoming)

        reasoning = self._think(state)
        logger.debug(f"[ReAct] Private reasoning: {reasoning[:200]}")
        response = self._act(state, reasoning)
        state.messages = add_messages(state.messages, [response])
        return response, state

    def _think(self, state: ReActAgentState) -> str:
        """Generate an ephemeral reasoning trace without tool access."""
        response = generate(
            model=self.llm,
            tools=[],
            messages=[
                *state.system_messages,
                *state.messages,
                UserMessage(role="user", content=THINK_PROMPT),
            ],
            call_name="react_think",
            **self.llm_args,
        )
        return str(response.content or "")

    def _act(self, state: ReActAgentState, reasoning: str) -> AssistantMessage:
        """Choose exactly one user response or tool call."""
        return generate(
            model=self.llm,
            tools=self.tools,
            messages=[
                *state.system_messages,
                *state.messages,
                UserMessage(
                    role="user",
                    content=ACT_PROMPT.format(reasoning=reasoning),
                ),
            ],
            call_name="react_act",
            **self.llm_args,
        )


def create_react_agent(tools, domain_policy, **kwargs):
    """Create the registered two-phase ReAct baseline."""
    return ReActAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )
