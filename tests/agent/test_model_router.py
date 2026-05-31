"""Tests for agent/model_router.py — covers all routing scenarios from handover."""
import sys, os, pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from agent.model_router import (
    AuditRecord, EscalationConditions, ModelRoute, ModelRouter, TaskType,
    get_model_router, load_router_from_config, reset_model_router, set_model_router,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_model_router()
    yield
    reset_model_router()


@pytest.fixture
def router():
    return ModelRouter()


# ── Flash task routing ────────────────────────────────────────────────────

FLASH_TASKS = [
    TaskType.CLASSIFICATION, TaskType.ENTITY_EXTRACTION, TaskType.FORMATTING,
    TaskType.SIMPLE_SUMMARY, TaskType.TOOL_RESULT_CONDENSE, TaskType.RETRY_REPAIR,
    TaskType.SCHEMA_VALIDATION, TaskType.SHORT_RATIONALE,
]

PRO_TASKS = [
    TaskType.DEEP_SCORING, TaskType.DEEP_EXTRACTION, TaskType.COMPLEX_SYNTHESIS,
    TaskType.FINAL_REVIEW, TaskType.CODE_REASONING, TaskType.ARCHITECTURE_DECISION,
    TaskType.HIGH_STAKES, TaskType.BETTING_RATIONALE, TaskType.DEFAULT,
]


class TestFlashRouting:
    @pytest.mark.parametrize("t", FLASH_TASKS)
    def test_routes_to_flash(self, router, t):
        r = router.route(t)
        assert r.tier == "flash"
        assert r.model == router.flash_model
        assert not r.escalated

    @pytest.mark.parametrize("t", FLASH_TASKS)
    def test_force_pro(self, router, t):
        r = router.route(t, force_pro=True, reason="audit")
        assert r.tier == "pro"
        assert r.model == router.pro_model
        assert r.escalated


class TestProRouting:
    @pytest.mark.parametrize("t", PRO_TASKS)
    def test_routes_to_pro(self, router, t):
        r = router.route(t)
        assert r.tier == "pro"
        assert r.model == router.pro_model
        assert not r.escalated

    @pytest.mark.parametrize("t", PRO_TASKS)
    def test_force_pro_noop(self, router, t):
        r = router.route(t, force_pro=True, reason="x")
        assert r.tier == "pro"
        assert not r.escalated  # already pro


class TestEscalation:
    def test_escalate_to_pro(self, router):
        r = router.escalate_to_pro(TaskType.CLASSIFICATION, reason="bad_json")
        assert r.tier == "pro"
        assert r.escalated
        assert r.escalation_reason == "bad_json"

    def test_error_triggers(self, router):
        assert router.should_escalate(EscalationConditions(has_error=True))

    def test_invalid_json_triggers(self, router):
        assert router.should_escalate(EscalationConditions(is_valid_json=False))

    def test_uncertain_triggers(self, router):
        assert router.should_escalate(EscalationConditions(is_uncertain=True))

    def test_deep_review_triggers(self, router):
        assert router.should_escalate(EscalationConditions(requires_deep_review=True))

    def test_safety_triggers(self, router):
        assert router.should_escalate(EscalationConditions(is_safety_sensitive=True))

    def test_clean_does_not_escalate(self, router):
        assert not router.should_escalate(EscalationConditions())


class TestAudit:
    def test_record(self, router):
        router.record_audit(AuditRecord(
            task_type=TaskType.CLASSIFICATION, selected_model="f", tier="flash"))
        assert len(router.get_audit_log()) == 1

    def test_usage_summary(self, router):
        router.record_audit(AuditRecord(
            task_type=TaskType.CLASSIFICATION, selected_model="f", tier="flash",
            prompt_token_estimate=100, output_token_estimate=50))
        router.record_audit(AuditRecord(
            task_type=TaskType.CODE_REASONING, selected_model="p", tier="pro",
            prompt_token_estimate=5000, output_token_estimate=1000))
        s = router.get_usage_summary()
        assert s["flash"]["calls"] == 1
        assert s["pro"]["calls"] == 1
        assert s["total_calls"] == 2

    def test_escalation_count(self, router):
        router.record_audit(AuditRecord(
            task_type=TaskType.CLASSIFICATION, selected_model="p", tier="pro",
            escalation_reason="invalid_json"))
        assert router.get_usage_summary()["escalations"] == 1


class TestSingleton:
    def test_default(self):
        assert get_model_router().flash_model == "deepseek-v4-flash"

    def test_set_get_reset(self):
        set_model_router(ModelRouter(flash_model="custom"))
        assert get_model_router().flash_model == "custom"
        reset_model_router()
        assert get_model_router().flash_model == "deepseek-v4-flash"


class TestConfigLoading:
    def test_full(self):
        r = load_router_from_config({"model_routing": {
            "flash_model": "a", "pro_model": "b",
            "flash_provider": "c", "pro_provider": "d"}})
        assert r.flash_model == "a"
        assert r.pro_model == "b"

    def test_defaults(self):
        r = load_router_from_config({})
        assert r.flash_model == "deepseek-v4-flash"

    def test_none(self):
        r = load_router_from_config(None)
        assert r.flash_model == "deepseek-v4-flash"

    def test_partial(self):
        r = load_router_from_config({"model_routing": {"flash_model": "only-flash"}})
        assert r.flash_model == "only-flash"
        assert r.pro_model == "deepseek-v4-pro"


class TestCoverage:
    def test_all_task_types_routed(self):
        from agent.model_router import _FLASH_TASKS, _PRO_TASKS
        missing = set(TaskType) - (_FLASH_TASKS | _PRO_TASKS)
        assert not missing, f"Unrouted: {[t.value for t in missing]}"

    def test_route_defaults(self):
        r = ModelRoute(model="x")
        assert r.tier == "flash"
        assert not r.escalated

    def test_conditions_defaults(self):
        c = EscalationConditions()
        assert not c.has_error
        assert c.is_valid_json

    def test_to_dict_roundtrip(self):
        mr = ModelRouter(flash_model="f1", pro_model="p1")
        d = mr.to_dict()
        r2 = ModelRouter.from_dict(d)
        assert r2.flash_model == "f1"
        assert r2.pro_model == "p1"
