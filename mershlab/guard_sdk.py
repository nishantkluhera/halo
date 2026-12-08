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

from dataclasses import dataclass, field
from typing import Any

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
