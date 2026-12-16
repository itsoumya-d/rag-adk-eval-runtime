# RAG & Agentic Eval Runtime

Lightweight production evaluation harness, vector retrieval sandbox, and multi-step trajectory verification runtime for enterprise LLM pipelines — tracking grounding accuracy, ordered tool-use verification, RBAC/PII egress guardrails, latency budgets, and hosted-model token cost regressions before release.

## Capabilities
- **RAG Ingestion & Cosine Retrieval (`rag_eval.ingestion_pipeline`, `rag_eval.retriever`)**: HTML normalization, email redaction, bounded overlap chunking, and filtered vector ranking.
- **Production Eval Harness (`rag_eval.agent_eval`)**: Citation coverage, expected keyword recall, latency, and token cost regression scoring.
- **Multi-Step Trajectory & Security Gate (`rag_eval.trajectory_guard`)**: Ordered tool-invocation subsequence validation, retry-thrash detection, caller clearance / tenant ACL enforcement, PII & secret egress scanning, and hosted-model cost/latency release gating.

## How to Run
```bash
pip install -e ".[dev]"
pytest -v
```
