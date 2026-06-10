from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable


def dcg(labels: list[float], k: int = 10) -> float:
    return sum((2**rel - 1) / math.log2(rank + 2) for rank, rel in enumerate(labels[:k]))


def ndcg_at_k(ranked_labels: list[float], k: int = 10) -> float:
    ideal = sorted(ranked_labels, reverse=True)
    ideal_dcg = dcg(ideal, k)
    if ideal_dcg == 0:
        return 0.0
    return dcg(ranked_labels, k) / ideal_dcg


def mrr_at_k(ranked_labels: list[float], k: int = 10) -> float:
    for rank, rel in enumerate(ranked_labels[:k], start=1):
        if rel > 0:
            return 1.0 / rank
    return 0.0


def grouped_ranking_metrics(
    rows: Iterable[dict], score_key: str = "score", k: int = 10, group_key: str = "query"
) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group_key])].append(row)

    ndcgs: list[float] = []
    mrrs: list[float] = []
    for docs in grouped.values():
        ranked = sorted(docs, key=lambda item: item[score_key], reverse=True)
        labels = [float(item["label"]) for item in ranked]
        ndcgs.append(ndcg_at_k(labels, k=k))
        mrrs.append(mrr_at_k(labels, k=k))

    if not ndcgs:
        return {f"ndcg@{k}": 0.0, f"mrr@{k}": 0.0, "queries": 0}
    return {
        f"ndcg@{k}": sum(ndcgs) / len(ndcgs),
        f"mrr@{k}": sum(mrrs) / len(mrrs),
        "queries": len(ndcgs),
    }
