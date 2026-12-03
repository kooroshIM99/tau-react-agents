![Tau ReAct Agents: architecture overview](docs/assets/overview.svg)

# Tau ReAct Agents

**Add inspectable ReAct agents to a benchmark without taking over its tool executor.**

Python · LangGraph · tau2-bench · Tool Schemas · Policy Guardrails

Local ReAct and LangGraph agent extensions for [Sierra Research's tau2-bench](https://github.com/sierra-research/tau2-bench). The focus is the boundary between an agent's decision process and the benchmark's official environment, tool execution, and action evaluation.

**The benchmark, domains, datasets, user simulator, and evaluation framework are upstream work.** This repository's portfolio contribution is the additional agents, policy guardrails, provider compatibility, and regression tests.

## Added components

| Component | Responsibility |
| --- | --- |
| [react_agent.py](src/tau2/agent/react_agent.py) | A small Think → Action → Observe baseline. |
| [langgraph_react_agent.py](src/tau2/agent/langgraph_react_agent.py) | A compiled decision graph with real tool schemas bound to the model. |
| [airline_guardrails.py](src/tau2/agent/airline_guardrails.py) | Deterministic checks around observed flight choices and policy-sensitive actions. |
| Compatibility settings | Connect the course provider settings to the benchmark's adapter. |

## Execution boundary

```mermaid
flowchart TD
  History[Conversation and tool observations] --> Agent[ReAct or LangGraph decision]
  Schemas[Official domain tool schemas] --> Agent
  Agent --> Action[Atomic assistant message and tool call]
  Action --> Host[tau2 orchestrator]
  Host --> Environment[Official tool execution and environment state]
  Environment --> Evaluation[Benchmark action evaluation]
  Environment --> History
```

The LangGraph variant deliberately does **not** execute tools through a separate `ToolNode`. The host benchmark must execute the returned call so environment changes and action checks remain visible to its evaluator.

## Setup

Requires Python 3.12 or 3.13 and `uv`.

```bash
uv sync --extra dev
cp .env.example .env
uv run tau2 check-data
```

Configure the provider credentials for the selected agent and user models. The local compatibility layer also recognizes `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL_NAME` from the course environment.

## Run a small evaluation

```bash
uv run tau2 run \
  --domain retail \
  --agent react_agent \
  --num-tasks 1 \
  --num-trials 1 \
  --max-concurrency 1
```

Use agent name `langgraph_react_agent` for the tool-aware graph variant. Evaluation runs call both agent and simulated-user models. For a meaningful comparison, hold task IDs, both models, model settings, budget, seed, timeouts, and trials fixed. See [the local baseline notes](docs/react-baseline.md).

## Verification

```bash
uv run pytest -q \
  tests/test_react_agent.py \
  tests/test_langgraph_react_agent.py \
  tests/test_airline_guardrails.py \
  tests/test_course_env_compat.py
```

**Recorded local audit — 2026-12-03:** these 17 extension tests passed. They cover registration, message reducers, schema preservation, atomic actions, returning observations to the model, guardrails, and provider compatibility. No fresh benchmark success rate or leaderboard score is claimed.

## Attribution and version scope

The local checkout declares tau2 version 1.0.1. Preserve [LICENSE](LICENSE), including Sierra Research's MIT copyright notice. Version-dependent benchmark data and grading behavior should be recorded with any future result.

Present this as an extension of tau2-bench with a clear implementation diff, rather than as an independently created benchmark platform.
