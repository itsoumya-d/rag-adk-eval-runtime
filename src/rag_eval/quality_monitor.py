"""Online RAG quality monitoring with baseline drift detection.

Scores each production query (retrieval recall@k / MRR against labelled
relevant docs, lexical groundedness of the answer, citation validity and
latency), keeps a rolling window of recent observations, and compares the
window against a stored baseline to flag regressions.
"""

import argparse
import json
import math
import re
import sys
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Sequence

from pydantic import BaseModel, Field

QUALITY_METRICS = ("recall_at_k", "mrr", "groundedness", "citation_validity")
LATENCY_METRIC = "latency_p95_ms"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were will with you your we our can should use using".split()
)


# --------------------------------------------------------------------------- metrics


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> Optional[float]:
    """Fraction of relevant docs found in the top-k retrieved. None if unlabelled."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = set(relevant)
    if not rel:
        return None
    return len(rel & set(retrieved[:k])) / len(rel)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> Optional[float]:
    """1 / rank of the first relevant doc (0.0 if none retrieved). None if unlabelled."""
    rel = set(relevant)
    if not rel:
        return None
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def _content_tokens(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def groundedness(answer: str, contexts: Iterable[str]) -> Optional[float]:
    """Share of the answer's content tokens that appear in the retrieved context.

    A cheap lexical proxy for faithfulness: answers that introduce many terms
    absent from the context score low. None when the answer has no content.
    """
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return None
    vocab = {t for ctx in contexts for t in _content_tokens(ctx)}
    return sum(1 for t in answer_tokens if t in vocab) / len(answer_tokens)


def citation_validity(cited: Iterable[str], retrieved: Iterable[str]) -> float:
    """Share of cited doc ids that were actually retrieved; 0.0 if nothing cited."""
    cited_set = set(cited)
    if not cited_set:
        return 0.0
    return len(cited_set & set(retrieved)) / len(cited_set)


def _percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    idx = max(0, math.ceil(pct / 100.0 * len(ordered)) - 1)
    return ordered[idx]


# --------------------------------------------------------------------------- models


class QueryObservation(BaseModel):
    query_id: str
    retrieved_doc_ids: List[str] = Field(default_factory=list)
    relevant_doc_ids: List[str] = Field(default_factory=list)
    contexts: List[str] = Field(default_factory=list)
    answer: str = ""
    cited_doc_ids: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class QueryScore(BaseModel):
    query_id: str
    recall_at_k: Optional[float]
    mrr: Optional[float]
    groundedness: Optional[float]
    citation_validity: float
    latency_ms: float


class QualityBaseline(BaseModel):
    metrics: Dict[str, float]
    sample_size: int

    def save(self, path: Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> "QualityBaseline":
        return cls.model_validate_json(Path(path).read_text())


class DriftAlert(BaseModel):
    metric: str
    baseline: float
    current: float
    delta: float
    severity: str  # "warning" | "critical"


class DriftReport(BaseModel):
    status: str  # "ok" | "regression" | "insufficient_data"
    window_size: int
    metrics: Dict[str, float]
    alerts: List[DriftAlert] = Field(default_factory=list)


# --------------------------------------------------------------------------- monitor


class RagQualityMonitor:
    """Rolling-window RAG quality monitor that flags drift against a baseline.

    Quality metrics alert when they drop by more than ``quality_tolerance``
    (absolute); p95 latency alerts when it grows by more than
    ``latency_tolerance`` (relative). A drop past twice the tolerance is critical.
    """

    def __init__(
        self,
        *,
        k: int = 5,
        window_size: int = 200,
        min_samples: int = 20,
        quality_tolerance: float = 0.05,
        latency_tolerance: float = 0.25,
    ) -> None:
        if window_size <= 0 or min_samples <= 0:
            raise ValueError("window_size and min_samples must be positive")
        if min_samples > window_size:
            raise ValueError("min_samples cannot exceed window_size")
        self.k = k
        self.min_samples = min_samples
        self.quality_tolerance = quality_tolerance
        self.latency_tolerance = latency_tolerance
        self._window: Deque[QueryScore] = deque(maxlen=window_size)

    def __len__(self) -> int:
        return len(self._window)

    def observe(self, obs: QueryObservation) -> QueryScore:
        score = QueryScore(
            query_id=obs.query_id,
            recall_at_k=recall_at_k(obs.retrieved_doc_ids, obs.relevant_doc_ids, self.k),
            mrr=reciprocal_rank(obs.retrieved_doc_ids, obs.relevant_doc_ids),
            groundedness=groundedness(obs.answer, obs.contexts),
            citation_validity=citation_validity(obs.cited_doc_ids, obs.retrieved_doc_ids),
            latency_ms=obs.latency_ms,
        )
        self._window.append(score)
        return score

    def snapshot(self) -> Dict[str, float]:
        """Mean of each quality metric over the window (skipping undefined values) and p95 latency."""
        out: Dict[str, float] = {}
        for name in QUALITY_METRICS:
            vals = [getattr(s, name) for s in self._window if getattr(s, name) is not None]
            if vals:
                out[name] = round(sum(vals) / len(vals), 4)
        if self._window:
            out[LATENCY_METRIC] = round(_percentile([s.latency_ms for s in self._window], 95), 3)
        return out

    def to_baseline(self) -> QualityBaseline:
        return QualityBaseline(metrics=self.snapshot(), sample_size=len(self._window))

    def check_drift(self, baseline: QualityBaseline) -> DriftReport:
        current = self.snapshot()
        if len(self._window) < self.min_samples:
            return DriftReport(status="insufficient_data", window_size=len(self._window), metrics=current)

        alerts: List[DriftAlert] = []
        for metric, base in baseline.metrics.items():
            if metric not in current:
                continue
            cur = current[metric]
            if metric == LATENCY_METRIC:
                limit = base * self.latency_tolerance
                regression = cur - base
            else:
                limit = self.quality_tolerance
                regression = base - cur
            # Round away float noise so a drop of exactly the tolerance does not alert.
            regression, limit = round(regression, 6), round(limit, 6)
            if regression > limit:
                alerts.append(
                    DriftAlert(
                        metric=metric,
                        baseline=base,
                        current=cur,
                        delta=round(cur - base, 4),
                        severity="critical" if regression > 2 * limit else "warning",
                    )
                )
        return DriftReport(
            status="regression" if alerts else "ok",
            window_size=len(self._window),
            metrics=current,
            alerts=alerts,
        )


# --------------------------------------------------------------------------- CLI


def _load_observations(path: Path) -> List[QueryObservation]:
    lines = Path(path).read_text().splitlines()
    return [QueryObservation.model_validate_json(ln) for ln in lines if ln.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score RAG query logs and flag quality drift against a baseline.")
    parser.add_argument("observations", type=Path, help="JSONL file, one QueryObservation per line")
    parser.add_argument("--baseline", type=Path, required=True, help="baseline JSON path")
    parser.add_argument("--write-baseline", action="store_true", help="write the window as the new baseline instead of checking")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--window-size", type=int, default=200)
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument("--quality-tolerance", type=float, default=0.05)
    parser.add_argument("--latency-tolerance", type=float, default=0.25)
    args = parser.parse_args(argv)

    observations = _load_observations(args.observations)
    monitor = RagQualityMonitor(
        k=args.k,
        window_size=args.window_size,
        min_samples=min(args.min_samples, args.window_size),
        quality_tolerance=args.quality_tolerance,
        latency_tolerance=args.latency_tolerance,
    )
    for obs in observations:
        monitor.observe(obs)

    if args.write_baseline:
        baseline = monitor.to_baseline()
        baseline.save(args.baseline)
        print(baseline.model_dump_json(indent=2))
        return 0

    report = monitor.check_drift(QualityBaseline.load(args.baseline))
    print(report.model_dump_json(indent=2))
    return 1 if report.status == "regression" else 0


if __name__ == "__main__":
    sys.exit(main())
