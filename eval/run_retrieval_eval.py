"""Local retrieval evaluation: Recall@k and MRR over a gold set, comparing
dense-only vs hybrid (BM25 + dense) ranking. Runs entirely locally — no API key.

Usage:
    python eval/run_retrieval_eval.py --gold eval/suites/retrieval_gold.yaml \
        --index data/index --k 4 --alpha 0.6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag import RagIndex  # noqa: E402
from eval.metrics import recall_at_k, reciprocal_rank  # noqa: E402


def _evaluate(index: RagIndex, queries: list[dict], k: int, alpha: float) -> tuple[float, float]:
    recalls, rrs = [], []
    for q in queries:
        hits = index.search(q["query"], top_k=k, alpha=alpha)
        retrieved = [h.chunk.source for h in hits]
        recalls.append(recall_at_k(retrieved, q["relevant"], k))
        rrs.append(reciprocal_rank(retrieved, q["relevant"]))
    n = len(queries)
    return sum(recalls) / n, sum(rrs) / n


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Recall@k / MRR: dense vs hybrid retrieval.")
    ap.add_argument("--gold", default="eval/suites/retrieval_gold.yaml")
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.6, help="dense weight for hybrid (0..1)")
    args = ap.parse_args()

    gold = yaml.safe_load(Path(args.gold).read_text(encoding="utf-8"))
    queries = gold["queries"] if isinstance(gold, dict) else gold
    index = RagIndex.load(args.index)

    dense_r, dense_m = _evaluate(index, queries, args.k, alpha=1.0)        # pure semantic
    hybrid_r, hybrid_m = _evaluate(index, queries, args.k, alpha=args.alpha)

    print(f"Retrieval eval over {len(queries)} queries (k={args.k})\n")
    print(f"{'mode':<18}{'Recall@k':>10}{'MRR':>8}")
    print(f"{'dense-only':<18}{dense_r:>10.3f}{dense_m:>8.3f}")
    print(f"{f'hybrid (a={args.alpha})':<18}{hybrid_r:>10.3f}{hybrid_m:>8.3f}")


if __name__ == "__main__":
    main()
