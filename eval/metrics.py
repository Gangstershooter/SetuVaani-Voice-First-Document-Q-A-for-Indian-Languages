"""Quantitative metrics for the SetuVaani eval harness.

Retrieval: Recall@k, MRR. ASR: WER, CER (via jiwer). Plus a percentile helper for
latency. Dependency-light — only WER/CER need jiwer, imported lazily.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant id appears in the top-k retrieved, else 0.0."""
    rel = set(relevant)
    return 1.0 if any(r in rel for r in list(retrieved)[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant id (0.0 if none is found)."""
    rel = set(relevant)
    for i, r in enumerate(retrieved, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (p in [0, 100]); 0.0 for empty input."""
    xs = sorted(values)
    if not xs:
        return 0.0
    if len(xs) == 1:
        return float(xs[0])
    rank = (p / 100.0) * (len(xs) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (rank - lo))


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate (lower is better), via jiwer."""
    import jiwer

    return float(jiwer.wer(reference, hypothesis))


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate (lower is better), via jiwer."""
    import jiwer

    return float(jiwer.cer(reference, hypothesis))
