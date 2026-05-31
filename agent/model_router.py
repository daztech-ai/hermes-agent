"""
Model Router — task-type-based model selection with Flash/Pro routing.

Routes low-risk agent steps to a cheap/fast model (Flash) and reserves
the expensive reasoning model (Pro) for complex, high-stakes work.
Implements Flash→Pro escalation when Flash returns invalid/uncertain output.

Design follows agent-usage-optimization-handover.md:
  - Default to Flash for classification, extraction, formatting, summaries,
    tool condensation, retries, schema validation, short rationale.
  - Pro only for deep scoring, complex synthesis, code reasoning, architecture,
    high-stakes (financial/legal/data-loss), final review.
  - Escalate Flash→Pro on: invalid JSON, uncertain result, safety-sensitive,
    explicit force_pro with audit reason.
  - Every call records: model, task_type, token estimates, escalation reason.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class TaskType(str, Enum):
    """Agent task types used for model routing decisions."""
    # Flash tier (cheap, fast)
    CLASSIFICATION = "classification"
    ENTITY_EXTRACTION = "entity_extraction"
    FORMATTING = "formatting"
    SIMPLE_SUMMARY = "simple_summary"
    TOOL_RESULT_CONDENSE = "tool_result_condense"
    RETRY_REPAIR = "retry_repair"
    SCHEMA_VALIDATION = "schema_validation"
    SHORT_RATIONALE = "short_rationale"
    DEFAULT = "default"

    # Pro tier (expensive, deep reasoning)
    DEEP_SCORING = "deep_scoring"
    DEEP_EXTRACTION = "deep_extraction"
    COMPLEX_SYNTHESIS = "complex_synthesis"
    FINAL_REVIEW = "final_review"
    CODE_REASONING = "code_reasoning"
    ARCHITECTURE_DECISION = "architecture_decision"
    HIGH_STAKES = "high_stakes"
    BETTING_RATIONALE = "betting_rationale"


_FLASH_TASKS: frozenset[TaskType] = frozenset({
    TaskType.CLASSIFICATION, TaskType.ENTITY_EXTRACTION, TaskType.FORMATTING,
    TaskType.SIMPLE_SUMMARY, TaskType.TOOL_RESULT_CONDENSE, TaskType.RETRY_REPAIR,
    TaskType.SCHEMA_VALIDATION, TaskType.SHORT_RATIONALE,
})

_PRO_TASKS: frozenset[TaskType] = frozenset({
    TaskType.DEEP_SCORING, TaskType.DEEP_EXTRACTION, TaskType.COMPLEX_SYNTHESIS,
    TaskType.FINAL_REVIEW, TaskType.CODE_REASONING, TaskType.ARCHITECTURE_DECISION,
    TaskType.HIGH_STAKES, TaskType.BETTING_RATIONALE, TaskType.DEFAULT,
})


@dataclass
class ModelRoute:
    """Routing decision for a single model call."""
    model: str
    provider: Optional[str] = None
    task_type: TaskType = TaskType.DEFAULT
    tier: str = "flash"
    reason: str = ""
    escalated: bool = False
    escalation_reason: str = ""


@dataclass
class AuditRecord:
    """Telemetry/audit record for a routed model call."""
    task_type: TaskType
    selected_model: str
    tier: str
    prompt_token_estimate: int = 0
    output_token_estimate: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    escalation_reason: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class EscalationConditions:
    """Input to the escalation check after a Flash call."""
    has_error: bool = False
    is_valid_json: bool = True
    is_uncertain: bool = False
    is_safety_sensitive: bool = False
    requires_deep_review: bool = False


class ModelRouter:
    """Routes agent tasks to Flash or Pro models based on task type."""

    def __init__(
        self,
        flash_model: str = "deepseek-v4-flash",
        pro_model: str = "deepseek-v4-pro",
        flash_provider: str = "deepseek",
        pro_provider: str = "deepseek",
        audit_callback: Optional[Callable[[AuditRecord], None]] = None,
    ):
        self.flash_model = flash_model
        self.pro_model = pro_model
        self.flash_provider = flash_provider
        self.pro_provider = pro_provider
        self.audit_callback = audit_callback
        self._audit_log: List[AuditRecord] = []

    def route(
        self, task_type: TaskType, *,
        force_pro: bool = False, reason: str = "",
    ) -> ModelRoute:
        if force_pro:
            route = ModelRoute(
                model=self.pro_model, provider=self.pro_provider,
                task_type=task_type, tier="pro",
                reason=reason or "force_pro",
                escalated=(task_type in _FLASH_TASKS),
                escalation_reason=reason or "explicit_force_pro",
            )
        elif task_type in _PRO_TASKS:
            route = ModelRoute(
                model=self.pro_model, provider=self.pro_provider,
                task_type=task_type, tier="pro",
                reason=reason or f"task_type_{task_type.value}_requires_pro",
            )
        else:
            route = ModelRoute(
                model=self.flash_model, provider=self.flash_provider,
                task_type=task_type, tier="flash",
                reason=reason or f"task_type_{task_type.value}_defaults_to_flash",
            )
        logger.debug("ModelRouter.route: %s → %s/%s (esc=%s)",
                      task_type.value, route.tier, route.model, route.escalated)
        return route

    def escalate_to_pro(self, original_task_type: TaskType, reason: str) -> ModelRoute:
        return ModelRoute(
            model=self.pro_model, provider=self.pro_provider,
            task_type=original_task_type, tier="pro",
            reason=reason, escalated=True, escalation_reason=reason,
        )

    def should_escalate(self, conditions: EscalationConditions) -> bool:
        return (conditions.has_error or not conditions.is_valid_json
                or conditions.is_uncertain or conditions.requires_deep_review
                or conditions.is_safety_sensitive)

    def record_audit(self, record: AuditRecord) -> None:
        self._audit_log.append(record)
        if self.audit_callback:
            try:
                self.audit_callback(record)
            except Exception as exc:
                logger.warning("Audit callback failed: %s", exc)

    def get_audit_log(self) -> List[AuditRecord]:
        return list(self._audit_log)

    def get_usage_summary(self) -> Dict[str, Any]:
        flash = [r for r in self._audit_log if r.tier == "flash"]
        pro = [r for r in self._audit_log if r.tier == "pro"]
        return {
            "flash": {
                "calls": len(flash),
                "prompt_tokens_est": sum(r.prompt_token_estimate for r in flash),
                "output_tokens_est": sum(r.output_token_estimate for r in flash),
            },
            "pro": {
                "calls": len(pro),
                "prompt_tokens_est": sum(r.prompt_token_estimate for r in pro),
                "output_tokens_est": sum(r.output_token_estimate for r in pro),
            },
            "escalations": sum(1 for r in self._audit_log if r.escalation_reason),
            "total_calls": len(self._audit_log),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flash_model": self.flash_model, "pro_model": self.pro_model,
            "flash_provider": self.flash_provider, "pro_provider": self.pro_provider,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelRouter":
        return cls(
            flash_model=data.get("flash_model", "deepseek-v4-flash"),
            pro_model=data.get("pro_model", "deepseek-v4-pro"),
            flash_provider=data.get("flash_provider", "deepseek"),
            pro_provider=data.get("pro_provider", "deepseek"),
        )


# ── Global singleton ──────────────────────────────────────────────────────

_router: Optional[ModelRouter] = None


def get_model_router() -> ModelRouter:
    global _router
    if _router is None:
        _router = ModelRouter()
    return _router


def set_model_router(router: ModelRouter) -> None:
    global _router
    _router = router


def reset_model_router() -> None:
    global _router
    _router = ModelRouter()


def load_router_from_config(config: Optional[Dict[str, Any]]) -> ModelRouter:
    routing_cfg = config.get("model_routing", {}) if config else {}
    router = ModelRouter(
        flash_model=routing_cfg.get("flash_model", "deepseek-v4-flash"),
        pro_model=routing_cfg.get("pro_model", "deepseek-v4-pro"),
        flash_provider=routing_cfg.get("flash_provider", "deepseek"),
        pro_provider=routing_cfg.get("pro_provider", "deepseek"),
    )
    set_model_router(router)
    return router
