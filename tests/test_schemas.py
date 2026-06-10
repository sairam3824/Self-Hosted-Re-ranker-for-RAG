import pytest
from pydantic import ValidationError

from reranker_service.schemas import RerankRequest


def test_rerank_request_rejects_blank_query():
    with pytest.raises(ValidationError):
        RerankRequest(query="   ", passages=["valid passage"])


def test_rerank_request_rejects_top_k_larger_than_passages():
    with pytest.raises(ValidationError):
        RerankRequest(query="valid query", passages=["one"], top_k=2)


def test_rerank_request_accepts_top_k_equal_to_passages():
    payload = RerankRequest(query="valid query", passages=["one"], top_k=1)

    assert payload.top_k == 1
