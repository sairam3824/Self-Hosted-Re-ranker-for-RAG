from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI

from reranker_service.schemas import RerankRequest, RerankResponse, RerankedPassage
from reranker_service.scoring import OnnxCrossEncoderScorer, TorchCrossEncoderScorer

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

app = FastAPI(
    title="Domain RAG Reranker",
    version="0.1.0",
    description="Cross-encoder reranking endpoint with PyTorch and ONNX backends.",
)


@lru_cache(maxsize=1)
def get_scorer():
    model_path = os.getenv("RERANKER_MODEL", DEFAULT_MODEL)
    backend = os.getenv("RERANKER_BACKEND", "torch").lower()
    device = os.getenv("RERANKER_DEVICE") or None
    max_length = int(os.getenv("RERANKER_MAX_LENGTH", "512"))

    if backend == "onnx":
        return OnnxCrossEncoderScorer(model_path, max_length=max_length)
    return TorchCrossEncoderScorer(model_path, device=device, max_length=max_length)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/rerank", response_model=RerankResponse)
def rerank(payload: RerankRequest) -> RerankResponse:
    top_k = payload.top_k or len(payload.passages)
    results = get_scorer().rerank(payload.query, payload.passages, top_k=top_k)
    return RerankResponse(
        query=payload.query,
        results=[RerankedPassage(**result) for result in results],
    )
