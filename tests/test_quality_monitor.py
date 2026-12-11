import json

import pytest
from rag_eval.quality_monitor import (
    QualityBaseline,
    QueryObservation,
    RagQualityMonitor,
    citation_validity,
    groundedness,
    main,
    recall_at_k,
    reciprocal_rank,
)

CONTEXT = "Vertex AI endpoints support autoscaling and request logging for deployed models."


def _healthy(i: int, latency: float = 100.0) -> QueryObservation:
    return QueryObservation(
        query_id=f"q{i}",
        retrieved_doc_ids=["doc-gcp", "doc-sec", "doc-rag"],
        relevant_doc_ids=["doc-gcp"],
        contexts=[CONTEXT],
        answer="Vertex AI endpoints support autoscaling and request logging.",
        cited_doc_ids=["doc-gcp"],
        latency_ms=latency,
    )


def _degraded(i: int) -> QueryObservation:
    # Relevant doc pushed out of the top results, answer drifts off-context, citation hallucinated.
    return QueryObservation(
        query_id=f"d{i}",
        retrieved_doc_ids=["doc-sec", "doc-rag", "doc-x", "doc-y", "doc-z", "doc-gcp"],
        relevant_doc_ids=["doc-gcp"],
        contexts=[CONTEXT],
        answer="Kubernetes pods restart nightly via cron jobs.",
        cited_doc_ids=["doc-missing"],
        latency_ms=100.0,
    )


# ----------------------------------------------------------------- metric math


def test_recall_at_k_counts_only_top_k():
    retrieved = ["a", "b", "c", "d"]
    assert recall_at_k(retrieved, ["a", "d"], k=2) == 0.5
    assert recall_at_k(retrieved, ["a", "d"], k=4) == 1.0
    assert recall_at_k(retrieved, ["z"], k=4) == 0.0


def test_recall_at_k_unlabelled_and_invalid_k():
    assert recall_at_k(["a"], [], k=3) is None
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], k=0)


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], ["c", "b"]) == 0.5
    assert reciprocal_rank(["a"], ["a"]) == 1.0
    assert reciprocal_rank(["a", "b"], ["z"]) == 0.0
    assert reciprocal_rank([], ["z"]) == 0.0
    assert reciprocal_rank(["a"], []) is None


def test_groundedness_lexical_overlap_ignores_stopwords_and_case():
    assert groundedness("The VERTEX endpoints", [CONTEXT]) == 1.0
    # content tokens: vertex, ai, kubernetes, clusters -> 2 of 4 grounded
    assert groundedness("Vertex AI and Kubernetes clusters", [CONTEXT]) == 0.5
    assert groundedness("anything at all", []) == 0.0


def test_groundedness_undefined_for_empty_answer():
    assert groundedness("", [CONTEXT]) is None
    assert groundedness("the and of", [CONTEXT]) is None


def test_citation_validity():
    assert citation_validity(["a", "b"], ["a", "c"]) == 0.5
    assert citation_validity([], ["a"]) == 0.0
    assert citation_validity(["a"], []) == 0.0


# ----------------------------------------------------------------- monitor


def test_monitor_rejects_invalid_config():
    with pytest.raises(ValueError):
        RagQualityMonitor(window_size=0)
    with pytest.raises(ValueError):
        RagQualityMonitor(window_size=5, min_samples=10)


def test_snapshot_skips_undefined_metrics_and_reports_p95_latency():
    mon = RagQualityMonitor(k=3, window_size=50, min_samples=1)
    assert mon.snapshot() == {}
    for i in range(18):
        mon.observe(_healthy(i, latency=100.0))
    for i in range(2):
        mon.observe(_healthy(90 + i, latency=1000.0))
    # unlabelled query with empty answer: excluded from recall/mrr/groundedness means
    mon.observe(QueryObservation(query_id="u", retrieved_doc_ids=["doc-gcp"], latency_ms=100.0))
    snap = mon.snapshot()
    assert snap["recall_at_k"] == 1.0
    assert snap["mrr"] == 1.0
    assert snap["groundedness"] == 1.0
    assert snap["citation_validity"] == round(20 / 21, 4)
    assert snap["latency_p95_ms"] == 1000.0


def test_rolling_window_evicts_old_observations():
    mon = RagQualityMonitor(k=3, window_size=5, min_samples=1)
    for i in range(5):
        mon.observe(_degraded(i))
    for i in range(5):
        mon.observe(_healthy(i))
    assert len(mon) == 5
    assert mon.snapshot()["recall_at_k"] == 1.0


def test_check_drift_reports_insufficient_data():
    mon = RagQualityMonitor(min_samples=10, window_size=10)
    for i in range(3):
        mon.observe(_degraded(i))
    baseline = QualityBaseline(metrics={"recall_at_k": 1.0}, sample_size=100)
    report = mon.check_drift(baseline)
    assert report.status == "insufficient_data"
    assert report.alerts == []


def test_check_drift_ok_when_within_tolerance():
    mon = RagQualityMonitor(k=3, window_size=20, min_samples=20)
    for i in range(20):
        mon.observe(_healthy(i))
    report = mon.check_drift(mon.to_baseline())
    assert report.status == "ok"
    assert report.alerts == []


def test_check_drift_threshold_boundary_and_severity():
    # 1 degraded query out of 20 -> recall drops by exactly 0.05 (not > tolerance)
    mon = RagQualityMonitor(k=3, window_size=20, min_samples=20, quality_tolerance=0.05)
    for i in range(19):
        mon.observe(_healthy(i))
    mon.observe(_degraded(0))
    baseline = QualityBaseline(metrics={"recall_at_k": 1.0}, sample_size=20)
    assert mon.check_drift(baseline).status == "ok"

    # 2 degraded -> drop 0.10, past tolerance but not 2x -> warning
    mon.observe(_degraded(1))
    report = mon.check_drift(baseline)
    assert report.status == "regression"
    assert [(a.metric, a.severity, a.delta) for a in report.alerts] == [("recall_at_k", "warning", -0.1)]

    # 5 degraded -> drop 0.25 -> critical
    for i in range(2, 5):
        mon.observe(_degraded(i))
    assert mon.check_drift(baseline).alerts[0].severity == "critical"


def test_check_drift_flags_latency_regression():
    mon = RagQualityMonitor(window_size=20, min_samples=20, latency_tolerance=0.25)
    for i in range(20):
        mon.observe(_healthy(i, latency=140.0))
    report = mon.check_drift(QualityBaseline(metrics={"latency_p95_ms": 100.0}, sample_size=20))
    assert report.status == "regression"
    assert report.alerts[0].metric == "latency_p95_ms"
    assert report.alerts[0].severity == "warning"


# ----------------------------------------------------------------- CLI


def _write_jsonl(path, observations):
    path.write_text("\n".join(o.model_dump_json() for o in observations) + "\n")


def test_cli_writes_baseline_then_detects_regression(tmp_path, capsys):
    baseline_path = tmp_path / "baseline.json"
    healthy_log = tmp_path / "healthy.jsonl"
    degraded_log = tmp_path / "degraded.jsonl"
    _write_jsonl(healthy_log, [_healthy(i) for i in range(20)])
    _write_jsonl(degraded_log, [_healthy(i) for i in range(10)] + [_degraded(i) for i in range(10)])

    assert main([str(healthy_log), "--baseline", str(baseline_path), "--write-baseline", "--k", "3"]) == 0
    assert QualityBaseline.load(baseline_path).sample_size == 20
    capsys.readouterr()

    assert main([str(healthy_log), "--baseline", str(baseline_path), "--k", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"

    assert main([str(degraded_log), "--baseline", str(baseline_path), "--k", "3"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "regression"
    assert {a["metric"] for a in report["alerts"]} == {"recall_at_k", "mrr", "groundedness", "citation_validity"}
