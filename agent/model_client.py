"""
ModelClient — task-type-aware LLM completion with Flash/Pro routing.

Wraps the existing AIAgent API call mechanism with mandatory task_type
routing, Flash→Pro escalation, and audit telemetry.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from agent.model_router import (
    AuditRecord, EscalationConditions, ModelRouter, TaskType, get_model_router,
)

logger = logging.getLogger(__name__)


class ModelClient:
    """Task-type-aware LLM completion client with Flash/Pro routing."""

    def __init__(self, agent: Any, router: Optional[ModelRouter] = None):
        self._agent = agent
        self._router = router or get_model_router()

    @property
    def router(self) -> ModelRouter:
        return self._router

    def complete(
        self, task_type: TaskType, messages: List[Dict[str, Any]], *,
        force_pro: bool = False, pro_reason: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **extra_kwargs,
    ) -> Dict[str, Any]:
        if force_pro and not pro_reason:
            raise ValueError("force_pro=True requires pro_reason (audit trail)")

        route = self._router.route(task_type, force_pro=force_pro, reason=pro_reason)
        prompt_est = self._estimate_tokens(messages, tools)

        response, usage = self._call_with_route(route, messages, tools,
                                                 max_tokens, temperature, **extra_kwargs)

        escalated = False
        if route.tier == "flash":
            conditions = self._check_escalation(response)
            if self._router.should_escalate(conditions):
                logger.info("Escalating Flash→Pro: %s reason=%s",
                            task_type.value, self._describe(conditions))
                pro_route = self._router.escalate_to_pro(
                    task_type, reason=self._describe(conditions))
                response, usage = self._call_with_route(
                    pro_route, messages, tools, max_tokens, temperature, **extra_kwargs)
                route = pro_route
                escalated = True

        output_est = self._estimate_output(response)
        audit = AuditRecord(
            task_type=task_type, selected_model=route.model, tier=route.tier,
            prompt_token_estimate=prompt_est, output_token_estimate=output_est,
            cache_hit_tokens=usage.get("cache_hit_tokens", 0) if usage else 0,
            cache_miss_tokens=usage.get("cache_miss_tokens", 0) if usage else 0,
            escalation_reason=route.escalation_reason,
        )
        self._router.record_audit(audit)
        return {"response": response, "route": route, "audit": audit, "escalated": escalated}

    def _call_with_route(self, route, messages, tools, max_tokens, temperature, **extra):
        agent = self._agent
        _orig_model = getattr(agent, "model", "")
        _orig_provider = getattr(agent, "provider", "")
        try:
            agent.model = route.model
            if route.provider:
                agent.provider = route.provider
            api_kwargs = agent._build_api_kwargs(messages)
            if tools is not None:
                api_kwargs["tools"] = tools
            if max_tokens is not None:
                api_kwargs["max_tokens"] = max_tokens
            if temperature is not None:
                api_kwargs["temperature"] = temperature
            api_kwargs.update(extra)
            response = agent._interruptible_api_call(api_kwargs)
            usage = {}
            if hasattr(response, "usage") and response.usage:
                u = response.usage
                cached = (getattr(u, "prompt_tokens_details", None)
                          and getattr(u.prompt_tokens_details, "cached_tokens", 0)) or 0
                usage = {
                    "prompt_tokens": getattr(u, "prompt_tokens", 0),
                    "completion_tokens": getattr(u, "completion_tokens", 0),
                    "cache_hit_tokens": cached,
                    "cache_miss_tokens": max(0, getattr(u, "prompt_tokens", 0) - cached),
                }
            return response, usage
        finally:
            agent.model = _orig_model
            if _orig_provider:
                agent.provider = _orig_provider

    @staticmethod
    def _check_escalation(response: Any) -> EscalationConditions:
        c = EscalationConditions()
        if isinstance(response, dict) and response.get("error"):
            c.has_error = True
        content = ""
        if isinstance(response, dict):
            content = str(response.get("content", ""))
        elif hasattr(response, "content"):
            content = str(response.content or "")
        stripped = (content or "").strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                c.is_valid_json = False
        cl = (content or "").lower()
        if any(m in cl for m in ["requires_deep_review", "uncertain",
                                  "low confidence", "needs verification"]):
            c.is_uncertain = True
        if "requires_deep_review" in cl:
            c.requires_deep_review = True
        return c

    @staticmethod
    def _describe(conditions: EscalationConditions) -> str:
        reasons = []
        if conditions.has_error: reasons.append("flash_error")
        if not conditions.is_valid_json: reasons.append("invalid_json")
        if conditions.is_uncertain: reasons.append("uncertain_output")
        if conditions.requires_deep_review: reasons.append("requires_deep_review")
        if conditions.is_safety_sensitive: reasons.append("safety_sensitive")
        return ", ".join(reasons) if reasons else "unknown"

    @staticmethod
    def _estimate_tokens(messages, tools=None) -> int:
        n = sum(len(str(m)) for m in messages)
        if tools: n += len(str(tools))
        return n // 4

    @staticmethod
    def _estimate_output(response) -> int:
        if isinstance(response, dict):
            return len(str(response.get("content", ""))) // 4
        elif hasattr(response, "content"):
            return len(str(response.content or "")) // 4
        return 0


def condense_tool_result(
    agent: Any, tool_output: str, *,
    router: Optional[ModelRouter] = None, max_output_tokens: int = 500,
) -> str:
    """Condense long tool output using Flash before Pro sees it."""
    if len(tool_output) <= 2000:
        return tool_output
    client = ModelClient(agent, router)
    try:
        result = client.complete(
            task_type=TaskType.TOOL_RESULT_CONDENSE,
            messages=[
                {"role": "system", "content": (
                    "Condense this tool output. Preserve actionable data: "
                    "file paths, error msgs, line numbers, exit codes, counts, "
                    "IDs, URLs, key values. Drop noise. Output directly."
                )},
                {"role": "user", "content": f"<tool_output>\n{tool_output}\n</tool_output>"},
            ],
            max_tokens=max_output_tokens, temperature=0.0,
        )
        response = result["response"]
        condensed = ""
        if hasattr(response, "content"):
            condensed = response.content or ""
        elif isinstance(response, dict):
            condensed = response.get("content", "") or ""
        if condensed.strip():
            return (f"[Condensed {len(tool_output)}→{len(condensed)} chars "
                    f"({100-len(condensed)*100//max(1,len(tool_output))}% reduction)]\n"
                    + condensed.strip())
    except Exception as exc:
        logger.warning("Tool condensation failed: %s", exc)
    return tool_output
