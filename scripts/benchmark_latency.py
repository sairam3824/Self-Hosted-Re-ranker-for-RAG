#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reranker_service.scoring import OnnxCrossEncoderScorer, TorchCrossEncoderScorer, timed_predict


def sample_passages(path: Path | None, count: int) -> list[str]:
    if path and path.exists():
        passages = []
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row.get("abstract") or row.get("text") or row.get("passage")
                if text:
                    passages.append(str(text))
                if len(passages) >= count:
                    break
        if passages:
            return passages
    return [
        "The model improves retrieval by scoring query and passage pairs jointly.",
        "A contrastive training set can teach a small reranker domain terminology.",
        "The evaluation uses NDCG and reciprocal rank over held-out candidate sets.",
        "Approximate nearest neighbor retrieval produces a first-stage candidate pool.",
    ][:count]


def main(args: argparse.Namespace) -> None:
    query = "Which paper proposes a domain-specific reranker for retrieval augmented generation?"
    passages = sample_passages(args.passages, args.num_passages)
    torch_scorer = TorchCrossEncoderScorer(args.torch_model, device=args.device, max_length=args.max_length)
    onnx_scorer = OnnxCrossEncoderScorer(args.onnx_model, max_length=args.max_length)

    results = {
        "torch": timed_predict(torch_scorer, query, passages, args.batch_size, args.repeats),
        "onnx": timed_predict(onnx_scorer, query, passages, args.batch_size, args.repeats),
    }
    results["speedup"] = results["torch"]["mean_ms"] / max(results["onnx"]["mean_ms"], 1e-9)
    print(json.dumps(results, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PyTorch and ONNX reranker latency.")
    parser.add_argument("--torch-model", default="models/domain-minilm-reranker")
    parser.add_argument("--onnx-model", default="models/domain-minilm-reranker-onnx")
    parser.add_argument("--passages", type=Path, default=Path("data/ml_abstracts.jsonl"))
    parser.add_argument("--num-passages", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
