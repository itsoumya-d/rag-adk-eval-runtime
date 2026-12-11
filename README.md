# RAG & Agentic Eval Runtime

Lightweight production evaluation harness and vector retrieval sandbox for ADK/LLM pipelines, tracking grounding accuracy, latency budgets, and token cost regressions.

## How to Run
```bash
pip install -e ".[dev]"
pytest -v
```

## Online RAG Quality Monitor

`rag_eval.quality_monitor` watches a deployed RAG pipeline after release. Each logged query is scored for:

- **recall@k** and **MRR** of retrieval against labelled relevant doc ids (unlabelled queries are skipped, not counted as zero)
- **groundedness**: share of the answer's content tokens found in the retrieved context (a cheap lexical faithfulness proxy)
- **citation validity**: share of cited doc ids that were actually retrieved (catches hallucinated citations)
- **p95 latency** over the window

Scores are kept in a rolling window and compared to a stored baseline. A quality metric that drops by more than `quality_tolerance` (absolute, default 0.05), or p95 latency that grows by more than `latency_tolerance` (relative, default 25%), raises an alert; twice the tolerance is `critical`. Below `min_samples` the report says `insufficient_data` instead of alerting on noise.

```python
from rag_eval.quality_monitor import QueryObservation, QualityBaseline, RagQualityMonitor

monitor = RagQualityMonitor(k=5, window_size=200, min_samples=20)
monitor.observe(QueryObservation(
    query_id="q1",
    retrieved_doc_ids=["doc-gcp", "doc-sec"],
    relevant_doc_ids=["doc-gcp"],
    contexts=["Vertex AI endpoints support autoscaling."],
    answer="Vertex AI endpoints support autoscaling.",
    cited_doc_ids=["doc-gcp"],
    latency_ms=120.0,
))
report = monitor.check_drift(QualityBaseline.load("baseline.json"))
print(report.model_dump_json(indent=2))  # status: ok | regression | insufficient_data
```

From the command line, with one `QueryObservation` JSON object per line:

```bash
# capture a baseline from a known-good period
python -m rag_eval.quality_monitor logs/week1.jsonl --baseline baseline.json --write-baseline
# check a later window; exits 1 on regression so it can gate a deploy or page on-call
python -m rag_eval.quality_monitor logs/today.jsonl --baseline baseline.json
```
