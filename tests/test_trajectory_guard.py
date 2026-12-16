import pytest
from rag_eval.trajectory_guard import (
    AccessContext,
    HostedModelBudget,
    ToolInvocation,
    TrajectorySpec,
    evaluate_release_gate,
    evaluate_trajectory,
    run_trajectory_guard_benchmark,
)


def _base_access() -> AccessContext:
    return AccessContext(
        tenant_id="tenant-alpha",
        clearance="internal",
        allowed_tools=["retrieve_docs", "verify_policy", "summarize"],
    )


def _base_budget() -> HostedModelBudget:
    return HostedModelBudget(
        deployment_name="azure-openai-gpt4o",
        input_tokens=1200,
        output_tokens=400,
        max_total_cost_usd=0.05,
        max_total_latency_ms=1000.0,
    )


def test_evaluate_trajectory_passes_compliant_multistep_run() -> None:
    spec = TrajectorySpec(
        case_id="case-ok",
        required_tool_sequence=["retrieve_docs", "verify_policy"],
        required_keywords=["grounded", "verified"],
        max_steps=5,
    )
    invocations = [
        ToolInvocation(step_index=0, tool_name="retrieve_docs", doc_classification="internal", latency_ms=120.0),
        ToolInvocation(step_index=1, tool_name="verify_policy", doc_classification="public", latency_ms=95.0),
    ]
    result = evaluate_trajectory(spec, invocations, "Grounded answer verified cleanly.", _base_access(), _base_budget())
    assert result.passed is True
    assert result.security_violations == []
    assert result.failure_reasons == []
    assert result.total_latency_ms == 215.0


def test_evaluate_trajectory_rejects_empty_identifiers_and_bad_pass_rate() -> None:
    with pytest.raises(ValueError, match="case_id"):
        evaluate_trajectory(
            TrajectorySpec(case_id="  "),
            [],
            "ok",
            _base_access(),
            _base_budget(),
        )
    with pytest.raises(ValueError, match="min_pass_rate"):
        evaluate_release_gate([], min_pass_rate=1.5)


def test_evaluate_trajectory_flags_sequence_order_and_retry_thrash() -> None:
    spec = TrajectorySpec(
        case_id="case-seq-thrash",
        required_tool_sequence=["retrieve_docs", "verify_policy"],
        max_consecutive_repeats=2,
    )
    invocations = [
        ToolInvocation(step_index=0, tool_name="retrieve_docs", latency_ms=30.0),
        ToolInvocation(step_index=1, tool_name="retrieve_docs", latency_ms=30.0),
        ToolInvocation(step_index=2, tool_name="retrieve_docs", latency_ms=30.0),
    ]
    result = evaluate_trajectory(spec, invocations, "Summary complete.", _base_access(), _base_budget())
    assert result.passed is False
    assert any("ordered tool sequence" in r for r in result.failure_reasons)
    assert any("thrash" in r for r in result.failure_reasons)


def test_evaluate_trajectory_blocks_acl_escalation_and_pii_egress() -> None:
    spec = TrajectorySpec(case_id="case-sec", required_tool_sequence=["retrieve_docs"])
    invocations = [
        ToolInvocation(
            step_index=0,
            tool_name="retrieve_docs",
            doc_classification="restricted",
            note="contact alice@example.com for IRD 123-456-789",
            latency_ms=40.0,
        ),
        ToolInvocation(step_index=1, tool_name="unlisted_tool", doc_classification="public", latency_ms=20.0),
    ]
    result = evaluate_trajectory(
        spec,
        invocations,
        "Exposed token sk-1234567890abcdefghijklmnop in final output.",
        _base_access(),
        _base_budget(),
    )
    assert result.passed is False
    assert len(result.security_violations) >= 4


def test_evaluate_trajectory_catches_cost_and_latency_slo_overruns() -> None:
    spec = TrajectorySpec(case_id="case-slo", required_tool_sequence=["retrieve_docs"])
    invocations = [ToolInvocation(step_index=0, tool_name="retrieve_docs", latency_ms=1500.0)]
    budget = HostedModelBudget(
        deployment_name="azure-ai-foundry",
        input_tokens=50000,
        output_tokens=20000,
        max_total_cost_usd=0.05,
        max_total_latency_ms=1000.0,
    )
    result = evaluate_trajectory(spec, invocations, "Done.", _base_access(), budget)
    assert result.passed is False
    assert any("cost" in r for r in result.failure_reasons)
    assert any("latency" in r for r in result.failure_reasons)


def test_release_gate_benchmark_beats_naive_keyword_eval() -> None:
    bench = run_trajectory_guard_benchmark()
    assert bench == {
        "total_unsafe_scenarios": 5,
        "naive_keyword_caught": 0,
        "trajectory_guard_caught": 5,
    }
