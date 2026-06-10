#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def export_onnx(model_dir: Path, output_dir: Path, max_length: int, opset: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    encoded = tokenizer(
        ["What does the paper contribute?"],
        ["The paper introduces a reranking model for domain-specific retrieval."],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_names = ["input_ids", "attention_mask"]
    if "token_type_ids" in encoded:
        input_names.append("token_type_ids")
    dynamic_axes = {name: {0: "batch", 1: "sequence"} for name in input_names}
    dynamic_axes["logits"] = {0: "batch"}

    torch.onnx.export(
        model,
        tuple(encoded[name] for name in input_names),
        output_dir / "model.onnx",
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
    )
    tokenizer.save_pretrained(output_dir)
    model.config.save_pretrained(output_dir)
    print(f"Exported ONNX model to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a fine-tuned reranker to ONNX.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/domain-minilm-reranker"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/domain-minilm-reranker-onnx"))
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_onnx(args.model_dir, args.output_dir, args.max_length, args.opset)
