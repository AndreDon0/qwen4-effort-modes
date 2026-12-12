# qwen4-effort-modes

Gives **Qwen4-35B-A3B**'s `max` and `ultra` reasoning-effort labels real behaviour on a
Hermes agent. Scoped strictly to the Qwen4-35B model family (basic **and** abliterated);
every other model or effort level passes through untouched.

| Effort you select | What actually happens |
|---|---|
| `max` | Runs at `xhigh`, and a rigorous-reasoning block is appended to the system prompt (explore alternatives, challenge assumptions, verify intermediates, check the final result independently). |
| `ultra` | Fans out to **4 independent sub-agents at `high`**, then **1 `xhigh` aggregation call** that compares the candidates, challenges conflicting assumptions, verifies intermediates and the final answer, and merges them into one reply. No wasted inference call. |
| anything else | Untouched (pass-through). |

## How it works

Both behaviours are first-class Hermes plugin **middleware**:

- `max` → `llm_request` middleware rewrites the outgoing payload (system prompt + effort).
- `ultra` → `llm_execution` middleware runs the 4 sub-agents itself, then calls
  `next_call(aggregated_request)` so the final answer comes back as a normal provider
  response.

The endpoint and model are taken from the live request context (`base_url`), with a
config fallback, so the plugin is portable across Hermes installs — nothing is hardcoded
to one machine.

## Requirements

- A Hermes install with plugin **middleware** support (`ctx.register_middleware`).
- The target model served over an **OpenAI-compatible** endpoint that accepts a
  top-level `reasoning_effort` field (e.g. your strata / llama-swap / vLLM route).
- The active model id must match the target substrings (see `QWEN4_EFFORT_MODE_MODELS`).

## Install on another Hermes

**Recommended — install from GitHub** (published at `AndreDon0/qwen4-effort-modes`):

```bash
hermes plugins install AndreDon0/qwen4-effort-modes
```

It clones into `~/.hermes/plugins/`; confirm the enable prompt (or pass `--enable`),
then check `hermes plugins show qwen4-effort-modes` → `Status: enabled`. A public repo
clones without any GitHub login on the target machine.

**Alternative — copy the folder manually:**

```bash
cp -r qwen4-effort-modes ~/.hermes/plugins/
hermes plugins enable qwen4-effort-modes
```

Then select `max` or `ultra` reasoning effort on a Qwen4-35B model. It activates
automatically for matching models; no per-session setup.

## Configuration (environment variables, all optional)

| Variable | Default | Purpose |
|---|---|---|
| `QWEN4_EFFORT_MODE_MODELS` | `qwen4,35b` | Comma-separated substrings; **all** must appear (case-insensitive) in the model id to activate. Covers `Qwen4-35B-A3B-IQ3_XXS` and `...-Abliterated`. |
| `QWEN4_EFFORT_MODE_SUBAGENTS` | `4` | Number of independent sub-agents for `ultra`. |
| `QWEN4_EFFORT_MODE_SUBAGENT_EFFORT` | `high` | Effort each sub-agent runs at. |
| `QWEN4_EFFORT_MODE_AGGREGATE_EFFORT` | `xhigh` | Effort of the aggregation call. |
| `QWEN4_EFFORT_MODE_MAX_TOKENS` | `0` | `0` = inherit the request's `max_tokens`; set a positive integer to cap sub-agent output. |
| `QWEN4_EFFORT_MODE_RIGOR` | (built-in) | The rigorous-reasoning block appended for `max`. |
| `QWEN4_EFFORT_MODE_AGGREGATE` | (built-in) | The aggregation system prompt for `ultra`. |

Set these in the environment Hermes runs under (e.g. `~/.hermes/.env` or the service unit)
to tune behaviour without editing code.

## Notes

- Runs **in-process** by default (`plugins.isolation` unset). The middleware is registered
  directly; verified firing on live `max`/`ultra` requests.
- `ultra` is deliberately expensive: 5 inferences per turn (4 sub-agents + 1 aggregation).
- If the sub-agents all fail, `ultra` falls back to a single normal call — it never breaks
  the turn.