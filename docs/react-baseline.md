# ReAct baseline

This project registers `react_agent`, a deliberately small baseline for text
evaluations:

1. **Think** with no tools available.
2. **Action** with the official domain tools available.
3. **Observe** the environment's tool result on the next turn.

The official domain policy is embedded in the system prompt. Before a tool call,
the model is instructed to check every required argument. If a value is missing
or ambiguous, it must ask the simulated user instead of inventing the value.

Private reasoning is passed only from the Think phase to the Action phase. It is
not persisted in the customer-visible conversation history.

## LangGraph tool-aware variant

The separately registered `langgraph_react_agent` keeps each decision inside a
compiled LangGraph graph. Tau2 environment tools are dynamically adapted with
LangChain's `@tool` decorator and attached to every model request with
`bind_tools`. This avoids a tool-blind planning call.

The graph deliberately does not use `ToolNode`: Tau2's orchestrator must execute
the returned tool calls so that environment state changes and benchmark action
checks remain visible to the evaluator. The next graph invocation observes the
result and continues the ReAct loop.

Run one Telecom task with the tool-aware agent:

```bash
.venv/bin/tau2 run \
  --domain telecom \
  --agent langgraph_react_agent \
  --agent-llm openai/gpt-5.6-luna \
  --user-llm openai/gpt-5.6-luna \
  --task-split-name small \
  --task-ids '[mobile_data_issue]bad_vpn[PERSONA:None]' \
  --num-trials 1 \
  --max-concurrency 1
```

## Local model configuration

The local `.env` reuses the previous course project variables:

```dotenv
LLM_API_KEY=...
LLM_BASE_URL=...
LLM_MODEL_NAME=...
```

The compatibility layer exposes the key and base URL to LiteLLM's OpenAI adapter.
The same model is used for the agent and user simulator by default.

## Commands

Run one Retail smoke task:

```bash
.venv/bin/tau2 run \
  --domain retail \
  --agent react_agent \
  --num-tasks 1 \
  --num-trials 1 \
  --max-concurrency 1 \
  --save-to react_baseline_smoke
```

For architecture comparisons, use an explicit shared list of 20 task IDs rather
than `--num-tasks 20`. Keep the task IDs, agent model, user model, model arguments,
seed, maximum steps, timeout, and number of trials identical across runs.
