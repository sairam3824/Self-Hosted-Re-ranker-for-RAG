#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reranker_service.metrics import grouped_ranking_metrics

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class TripleDataset(Dataset):
    def __init__(self, triples: list[dict], tokenizer, max_length: int, target_margin: float):
        self.triples = triples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.target_margin = target_margin

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int) -> dict:
        item = self.triples[idx]
        return {
            "query": item["query"],
            "positive": item["positive_passage"],
            "negative": item["hard_negative_passage"],
            "target_margin": float(item.get("target_margin", self.target_margin)),
        }

    def collate(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        queries = [item["query"] for item in batch]
        positives = [item["positive"] for item in batch]
        negatives = [item["negative"] for item in batch]
        pos_features = self.tokenizer(
            queries,
            positives,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        neg_features = self.tokenizer(
            queries,
            negatives,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "pos": pos_features,
            "neg": neg_features,
            "target_margin": torch.tensor(
                [item["target_margin"] for item in batch], dtype=torch.float32
            ),
        }


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def choose_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def batch_to_device(features: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in features.items()}


@torch.no_grad()
def score_pairs(model, tokenizer, query: str, passages: list[str], device: torch.device, max_length: int):
    model.eval()
    scores = []
    for start in range(0, len(passages), 32):
        batch = passages[start : start + 32]
        features = tokenizer(
            [query] * len(batch),
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model(**batch_to_device(features, device)).logits.reshape(-1)
        scores.extend(logits.detach().cpu().float().tolist())
    return scores


def evaluate_triples(model, tokenizer, triples: list[dict], device: torch.device, max_length: int) -> dict:
    rows = []
    for item in triples:
        passages = [item["positive_passage"], item["hard_negative_passage"]]
        scores = score_pairs(model, tokenizer, item["query"], passages, device, max_length)
        rows.append({"query": item["query"], "label": 1, "score": scores[0]})
        rows.append({"query": item["query"], "label": 0, "score": scores[1]})
    return grouped_ranking_metrics(rows, k=10)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    triples = read_jsonl(args.train_file)
    if not triples:
        raise SystemExit(f"No training triples found in {args.train_file}")

    random.shuffle(triples)
    split_at = max(1, int(len(triples) * (1 - args.holdout)))
    train_triples = triples[:split_at]
    eval_triples = triples[split_at:] or triples[: min(100, len(triples))]

    device = choose_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1)
    model.to(device)

    dataset = TripleDataset(train_triples, tokenizer, args.max_length, args.target_margin)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dataset.collate,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    best_metric = -1.0
    use_amp = args.mixed_precision and device.type in {"cuda", "mps"}

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        progress = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            target_margin = batch["target_margin"].to(device)

            if use_amp:
                dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
                with torch.autocast(device_type=device.type, dtype=dtype):
                    pos_scores = model(**batch_to_device(batch["pos"], device)).logits.reshape(-1)
                    neg_scores = model(**batch_to_device(batch["neg"], device)).logits.reshape(-1)
                    loss = F.mse_loss(pos_scores - neg_scores, target_margin)
            else:
                pos_scores = model(**batch_to_device(batch["pos"], device)).logits.reshape(-1)
                neg_scores = model(**batch_to_device(batch["neg"], device)).logits.reshape(-1)
                loss = F.mse_loss(pos_scores - neg_scores, target_margin)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
            progress.set_postfix(loss=f"{np.mean(losses[-20:]):.4f}")

        metrics = evaluate_triples(model, tokenizer, eval_triples, device, args.max_length)
        metric = metrics["ndcg@10"]
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": float(np.mean(losses)),
                    "eval": metrics,
                },
                indent=2,
            )
        )
        if metric > best_metric:
            best_metric = metric
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            (output_dir / "training_metrics.json").write_text(
                json.dumps({"best_epoch": epoch, "best_ndcg@10": best_metric, "eval": metrics}, indent=2)
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a MiniLM cross-encoder reranker.")
    parser.add_argument("--train-file", type=Path, default=Path("data/synthetic_triples.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/domain-minilm-reranker"))
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--target-margin", type=float, default=1.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default=None)
    parser.add_argument("--mixed-precision", action="store_true", default=True)
    parser.add_argument("--no-mixed-precision", action="store_false", dest="mixed_precision")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
