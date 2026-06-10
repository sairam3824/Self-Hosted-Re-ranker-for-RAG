from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
from typing import Iterable

import numpy as np


class BaseScorer(ABC):
    @abstractmethod
    def predict(self, query: str, passages: list[str], batch_size: int = 32) -> np.ndarray:
        """Return one relevance score per passage."""

    def rerank(self, query: str, passages: list[str], top_k: int | None = None) -> list[dict]:
        scores = self.predict(query, passages)
        order = np.argsort(-scores)
        if top_k is not None:
            order = order[:top_k]
        return [
            {
                "rank": rank,
                "index": int(idx),
                "passage": passages[int(idx)],
                "score": float(scores[int(idx)]),
            }
            for rank, idx in enumerate(order, start=1)
        ]


class TorchCrossEncoderScorer(BaseScorer):
    def __init__(self, model_name_or_path: str, device: str | None = None, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        kwargs = {"max_length": max_length}
        if device:
            kwargs["device"] = device
        self.model = CrossEncoder(model_name_or_path, **kwargs)

    def predict(self, query: str, passages: list[str], batch_size: int = 32) -> np.ndarray:
        pairs = [(query, passage) for passage in passages]
        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(scores, dtype=np.float32).reshape(-1)


class OnnxCrossEncoderScorer(BaseScorer):
    def __init__(
        self,
        model_dir: str | Path,
        providers: Iterable[str] | None = None,
        max_length: int = 512,
    ):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        onnx_path = model_dir / "model.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing ONNX model at {onnx_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.max_length = max_length
        provider_list = list(providers) if providers else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=provider_list)
        self.input_names = {input_meta.name for input_meta in self.session.get_inputs()}

    def predict(self, query: str, passages: list[str], batch_size: int = 32) -> np.ndarray:
        scores: list[np.ndarray] = []
        for start in range(0, len(passages), batch_size):
            batch_passages = passages[start : start + batch_size]
            encoded = self.tokenizer(
                [query] * len(batch_passages),
                batch_passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            inputs = {name: value for name, value in encoded.items() if name in self.input_names}
            logits = self.session.run(None, inputs)[0]
            scores.append(np.asarray(logits, dtype=np.float32).reshape(-1))
        return np.concatenate(scores) if scores else np.asarray([], dtype=np.float32)


def timed_predict(
    scorer: BaseScorer, query: str, passages: list[str], batch_size: int = 32, repeats: int = 5
) -> dict:
    latencies_ms = []
    for _ in range(repeats):
        start = perf_counter()
        scorer.predict(query, passages, batch_size=batch_size)
        latencies_ms.append((perf_counter() - start) * 1000)
    values = np.asarray(latencies_ms, dtype=np.float32)
    return {
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "runs": repeats,
        "passages": len(passages),
    }
