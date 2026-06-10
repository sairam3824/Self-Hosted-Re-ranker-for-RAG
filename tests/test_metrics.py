from reranker_service.metrics import grouped_ranking_metrics, mrr_at_k, ndcg_at_k


def test_mrr_at_k():
    assert mrr_at_k([0, 0, 1], k=10) == 1 / 3
    assert mrr_at_k([0, 0, 0], k=10) == 0


def test_ndcg_prefers_relevant_first():
    assert ndcg_at_k([1, 0], k=10) > ndcg_at_k([0, 1], k=10)


def test_grouped_metrics():
    rows = [
        {"query": "q1", "label": 1, "score": 0.9},
        {"query": "q1", "label": 0, "score": 0.1},
        {"query": "q2", "label": 0, "score": 0.8},
        {"query": "q2", "label": 1, "score": 0.7},
    ]
    metrics = grouped_ranking_metrics(rows, k=10)
    assert metrics["queries"] == 2
    assert 0 < metrics["ndcg@10"] <= 1
    assert metrics["mrr@10"] == 0.75


def test_grouped_metrics_can_use_explicit_group_key():
    rows = [
        {"query": "same", "group_id": "a", "label": 1, "score": 0.9},
        {"query": "same", "group_id": "a", "label": 0, "score": 0.1},
        {"query": "same", "group_id": "b", "label": 0, "score": 0.9},
        {"query": "same", "group_id": "b", "label": 1, "score": 0.1},
    ]

    metrics = grouped_ranking_metrics(rows, k=10, group_key="group_id")

    assert metrics["queries"] == 2
    assert metrics["mrr@10"] == 0.75
