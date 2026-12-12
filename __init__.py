"""qwen4-effort-modes — real behaviour for Qwen4-35B's `max` and `ultra` effort labels.

- max   -> runs at xhigh, and the system prompt gains a rigorous-reasoning block
           (explore alternatives, challenge assumptions, verify intermediates,
           check the final result independently).
- ultra -> fans out to 4 independent sub-agents at `high`, then 1 aggregation call
           at `xhigh` that compares, challenges, verifies and merges the answers.

Scoped to Qwen4-35B-A3B (basic + abliterated) only — matched by substrings in the
model id. Every other model or effort level passes through untouched.

Mechanism (both are first-class Hermes plugin middleware):
- max   : `llm_request` middleware rewrites the outgoing payload (system prompt + effort).
- ultra : `llm_execution` middleware runs the 4 sub-agents itself, then calls
          `next_call(aggregated_request)` so the final answer comes back as a normal
          provider response — no wasted inference call.

Endpoint/model come from the live request context (`base_url`), with a config
fallback, so the plugin is portable across Hermes installs. Substrings are tunable
via QWEN4_EFFORT_MODE_MODELS (default "qwen4,35b"; all must appear, case-insensitive).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# All substrings must appear (case-insensitive) in the model id to activate.
_TARGET_TOKENS = [
    t.strip().lower()
    for t in os.environ.get("QWEN4_EFFORT_MODE_MODELS", "qwen4,35b").split(",")
    if t.strip()
]

RIGOR_BLOCK = os.environ.get("QWEN4_EFFORT_MODE_RIGOR", (
    "\n\n[Rigorous reasoning mode]\n"
    "- Explore alternative solutions before committing to one.\n"
    "- Challenge your own assumptions.\n"
    "- Verify intermediate results as you go.\n"
    "- Check the final solution independently before answering."
))

AGGREGATE_SYSTEM = os.environ.get("QWEN4_EFFORT_MODE_AGGREGATE", (
    "You are given the same question answered independently by several sub-agents. "
    "Produce the single best final answer.\n"
    "Do extra work: compare the candidates, challenge conflicting assumptions, "
    "verify intermediate results and the final answer independently, and resolve "
    "disagreements. Return only the final answer — no preamble."
))

SUBAGENT_COUNT = int(os.environ.get("QWEN4_EFFORT_MODE_SUBAGENTS", "4"))
SUBAGENT_EFFORT = os.environ.get("QWEN4_EFFORT_MODE_SUBAGENT_EFFORT", "high")
AGGREGATE_EFFORT = os.environ.get("QWEN4_EFFORT_MODE_AGGREGATE_EFFORT", "xhigh")
MAX_EFFORT_TOKENS = int(os.environ.get("QWEN4_EFFORT_MODE_MAX_TOKENS", "0") or 0)  # 0 = inherit request


# ---------------------------------------------------------------- helpers

def _is_target(model) -> bool:
    m = (model or "").lower()
    return bool(_TARGET_TOKENS) and all(t in m for t in _TARGET_TOKENS)


def _effort(request) -> str:
    """Read reasoning_effort from the outgoing payload (top level or extra_body)."""
    for src in (request, request.get("extra_body") or {}):
        if isinstance(src, dict):
            e = src.get("reasoning_effort")
            if isinstance(e, str) and e.strip():
                return e.strip().lower()
    return ""


def _messages(request) -> list:
    msgs = request.get("messages")
    return msgs if isinstance(msgs, list) else []


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text") or "")
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return "" if content is None else str(content)


def _last_user_text(msgs) -> str:
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            return _content_text(m.get("content"))
    return ""


def _augment_system(request, block: str) -> dict:
    """Append `block` to the system message (or prepend one if absent)."""
    msgs = [dict(m) if isinstance(m, dict) else m for m in _messages(request)]
    for i, m in enumerate(msgs):
        if isinstance(m, dict) and m.get("role") == "system":
            content = m.get("content")
            if isinstance(content, list):
                msgs[i]["content"] = content + [{"type": "text", "text": block}]
            else:
                msgs[i]["content"] = _content_text(content) + block
            return dict(request, messages=msgs)
    return dict(request, messages=[{"role": "system", "content": block.strip()}] + msgs)


def _set_effort(request, effort: str) -> dict:
    req = dict(request)
    req["reasoning_effort"] = effort
    eb = req.get("extra_body")
    if isinstance(eb, dict):
        req["extra_body"] = {**eb, "reasoning_effort": effort}
    return req


def _resolve_base_url(context_base) -> str:
    base = (context_base or "").strip()
    if base:
        return base.rstrip("/")
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly() or {}
        base = str((cfg.get("model") or {}).get("base_url") or "").strip()
    except Exception as exc:
        logger.debug("qwen4-effort-modes: config fallback failed (%s)", exc)
    return base.rstrip("/") if base else ""


def _chat(base_url: str, model: str, messages: list, effort: str, max_tokens: int, timeout: int = 600):
    """One non-streaming chat completion. Returns the assistant content string."""
    body = {"model": model, "messages": messages, "stream": False, "reasoning_effort": effort}
    if max_tokens and max_tokens > 0:
        body["max_tokens"] = max_tokens
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.load(resp)
    choice = out["choices"][0]
    return _content_text(choice.get("message", {}).get("content"))


def _max_tokens_for(request) -> int:
    if MAX_EFFORT_TOKENS > 0:
        return MAX_EFFORT_TOKENS
    mt = request.get("max_tokens")
    return mt if isinstance(mt, int) and mt > 0 else 4096


# ---------------------------------------------------------------- max (llm_request)

def _max_middleware(request, model=None, **kwargs):
    """max -> xhigh + rigorous-reasoning block in the system prompt."""
    try:
        if not _is_target(model) or _effort(request) != "max":
            return None
        req = _augment_system(request, RIGOR_BLOCK)
        req = _set_effort(req, "xhigh")
        logger.info("qwen4-effort-modes: max -> xhigh + rigor block (model=%s)", model)
        return {"request": req, "source": "qwen4-effort-modes", "reason": "max->xhigh+rigor"}
    except Exception as exc:
        logger.warning("qwen4-effort-modes: max middleware failed (%s); passing through", exc)
        return None


# ---------------------------------------------------------------- ultra (llm_execution)

def _build_aggregation(request, model: str, base_url: str):
    """Run the sub-agents, then return the aggregation request (or None on total failure)."""
    msgs = _messages(request)
    max_tokens = _max_tokens_for(request)
    with ThreadPoolExecutor(max_workers=SUBAGENT_COUNT) as pool:
        futures = [pool.submit(_chat, base_url, model, msgs, SUBAGENT_EFFORT, max_tokens)
                   for _ in range(SUBAGENT_COUNT)]
        answers = []
        for fut in futures:
            try:
                text = fut.result()
                if text.strip():
                    answers.append(text.strip())
            except Exception as exc:
                logger.warning("qwen4-effort-modes: sub-agent failed (%s)", exc)
    if not answers:
        return None
    question = _last_user_text(msgs)
    candidates = "\n\n".join(f"### Candidate {i + 1}\n{a}" for i, a in enumerate(answers))
    agg_messages = [
        {"role": "system", "content": AGGREGATE_SYSTEM},
        {"role": "user", "content": question + "\n\nIndependent candidate answers:\n" + candidates},
    ]
    logger.info("qwen4-effort-modes: ultra -> %d x %s sub-agents + %s aggregate",
                len(answers), SUBAGENT_EFFORT, AGGREGATE_EFFORT)
    return _set_effort(dict(request, messages=agg_messages), AGGREGATE_EFFORT)


def _ultra_middleware(request, next_call, model=None, base_url=None, **kwargs):
    """ultra -> 4 sub-agents at high, then 1 xhigh aggregation. next_call is invoked exactly once."""
    if not _is_target(model) or _effort(request) != "ultra":
        return next_call(request)
    base_url = _resolve_base_url(base_url)
    agg = None
    if base_url:
        try:
            agg = _build_aggregation(request, model, base_url)
        except Exception as exc:
            logger.warning("qwen4-effort-modes: ultra fan-out failed (%s); single call", exc)
    else:
        logger.warning("qwen4-effort-modes: no base_url resolved; ultra falls back to a single call")
    if agg is None:
        return next_call(request)
    return next_call(agg)


# ---------------------------------------------------------------- registration

def register(ctx) -> None:
    ctx.register_middleware("llm_request", _max_middleware)
    ctx.register_middleware("llm_execution", _ultra_middleware)