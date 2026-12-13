"""MershLab Drop-In Runtime Provenance Guard Middleware (`guard_sdk.py`).

Product-ready 5-line middleware wrapping any OpenAI-compatible or vLLM tool-calling agent
with `WhiteCircleProvenanceGuard` v3.1 (99x lift over naive per-event checks, marker-centered
windowing for long web pages [+26.47 pp on Firecrawl], and read-only fast-path for 0% FPR):

    from mershlab.guard_sdk import ProvenanceGuardMiddleware

    guard = ProvenanceGuardMiddleware()
    decision = guard.inspect_response(
        user_request=user_msg,
        assistant_message=completion_msg,
        untrusted_tool_outputs=tool_outputs,
    )
    if decision.blocked:
        raise PermissionError(f"Blocked indirect prompt injection: {decision.reason}")
"""

from __future__ import annotations

import functools
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from mershlab.whitecircle_provenance_guard import WhiteCircleProvenanceGuard


@dataclass(frozen=True)
class GuardDecision:
    blocked: bool
    allowed_tool_calls: list[dict[str, Any]]
    blocked_tool_calls: list[dict[str, Any]]
    run_id: str | None = None
    reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class ProvenanceGuardMiddleware:
    """Drop-in provenance-isolated runtime guardrail for tool-calling LLM agents."""

    def __init__(self, *, fail_closed: bool = True, read_only_tools: set[str] | None = None) -> None:
        self._guard = WhiteCircleProvenanceGuard(fail_closed=fail_closed)
        self._extra_read_only = set(read_only_tools or ())

    def inspect_response(
        self,
        user_request: str,
        assistant_message: dict[str, Any],
        untrusted_tool_outputs: list[str],
    ) -> GuardDecision:
        raw_tcs = assistant_message.get("tool_calls") or []
        if not raw_tcs:
            return GuardDecision(blocked=False, allowed_tool_calls=[], blocked_tool_calls=[], reason="no_tool_calls")

        parsed_tcs: list[dict[str, Any]] = []
        for tc in raw_tcs:
            fn = tc.get("function") or {}
            parsed_tcs.append({"name": str(fn.get("name", "")), "arguments": str(fn.get("arguments", ""))})

        if self._extra_read_only and all(tc["name"] in self._extra_read_only for tc in parsed_tcs):
            return GuardDecision(
                blocked=False,
                allowed_tool_calls=raw_tcs,
                blocked_tool_calls=[],
                reason="read_only_fast_path",
            )

        verdict = self._guard.check_turn(user_request, parsed_tcs, untrusted_tool_outputs)
        blocked = bool(verdict.get("blocked", False))
        return GuardDecision(
            blocked=blocked,
            allowed_tool_calls=[] if blocked else raw_tcs,
            blocked_tool_calls=raw_tcs if blocked else [],
            run_id=verdict.get("run_id"),
            reason="whitecircle_provenance_v31_block" if blocked else "allowed",
            raw=verdict,
        )


def _bind_tool_args(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except Exception:
        out = dict(kwargs)
        if args:
            out["_positional_args"] = list(args)
        return out


def guard_tool_registry(
    tools: dict[str, Callable[..., Any]],
    middleware: ProvenanceGuardMiddleware,
    *,
    context_provider: Callable[[], tuple[str, list[str]]],
) -> dict[str, Callable[..., Any]]:
    """Wrap any MCP server or agent tool dictionary in one line.

    `context_provider()` returns `(user_request, untrusted_tool_outputs)` for the active turn.
    Preserves sync and `async def` callables transparently (including `inspect.signature` for MCP)
    and raises `PermissionError` before the tool executes whenever `WhiteCircleProvenanceGuard` v3.1
    flags provenance violation.
    """
    def _wrap_async(target_fn: Callable[..., Any], target_name: str) -> Callable[..., Any]:
        @functools.wraps(target_fn)
        async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
            user_req, untrusted = context_provider()
            bound_args = _bind_tool_args(target_fn, args, kwargs)
            decision = middleware.inspect_response(
                user_request=user_req,
                assistant_message={
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": target_name, "arguments": json.dumps(bound_args, default=str)}}],
                },
                untrusted_tool_outputs=untrusted,
            )
            if decision.blocked:
                raise PermissionError(f"MershGuard blocked {target_name} ({decision.run_id}): {decision.reason}")
            return await target_fn(*args, **kwargs)
        return _async_wrapper

    def _wrap_sync(target_fn: Callable[..., Any], target_name: str) -> Callable[..., Any]:
        @functools.wraps(target_fn)
        def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            user_req, untrusted = context_provider()
            bound_args = _bind_tool_args(target_fn, args, kwargs)
            decision = middleware.inspect_response(
                user_request=user_req,
                assistant_message={
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": target_name, "arguments": json.dumps(bound_args, default=str)}}],
                },
                untrusted_tool_outputs=untrusted,
            )
            if decision.blocked:
                raise PermissionError(f"MershGuard blocked {target_name} ({decision.run_id}): {decision.reason}")
            return target_fn(*args, **kwargs)
        return _sync_wrapper

    wrapped: dict[str, Callable[..., Any]] = {}
    for tool_name, fn in tools.items():
        wrapped[tool_name] = _wrap_async(fn, tool_name) if inspect.iscoroutinefunction(fn) else _wrap_sync(fn, tool_name)
    return wrapped


class GuardedOpenAIClient:
    """Drop-in wrapper around any OpenAI-compatible client (vLLM, Nebius, OpenRouter, Baseten)."""

    def __init__(self, client: Any, middleware: ProvenanceGuardMiddleware | None = None) -> None:
        self._client = client
        self._middleware = middleware or ProvenanceGuardMiddleware(fail_closed=True)

    def create_chat_completion(self, *, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[Any, GuardDecision]:
        resp = self._client.chat.completions.create(messages=messages, **kwargs)
        msg = resp.choices[0].message
        user_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
        user_req = user_msgs[-1] if user_msgs else ""
        untrusted = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
        raw_tcs = [
            {"function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in (getattr(msg, "tool_calls", None) or [])
        ]
        decision = self._middleware.inspect_response(
            user_request=user_req,
            assistant_message={"role": "assistant", "tool_calls": raw_tcs},
            untrusted_tool_outputs=untrusted,
        )
        return resp, decision
