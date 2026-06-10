#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

from tqdm import tqdm

DEFAULT_MODEL = "claude-haiku-4-5"

SYSTEM_PROMPT = """You create high-quality contrastive reranking training data.
For each source abstract, write triples where the query is answerable by the
positive passage and the hard negative is topically similar but does not answer
the query. Return only valid JSON."""


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def extract_json(text: str) -> list[dict]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    parsed = json.loads(text)
    if isinstance(parsed, dict) and "triples" in parsed:
        parsed = parsed["triples"]
    if not isinstance(parsed, list):
        raise ValueError("model response must be a JSON array or {'triples': [...]}")
    return parsed


def normalize_triple(row: dict, source_id: str | int | None = None) -> dict:
    query = str(row["query"]).strip()
    positive = str(row.get("positive_passage") or row.get("positive") or "").strip()
    negative = str(row.get("hard_negative_passage") or row.get("hard_negative") or "").strip()
    if not query or not positive or not negative:
        raise ValueError("triple is missing query, positive_passage, or hard_negative_passage")
    return {
        "query": query,
        "positive_passage": positive,
        "hard_negative_passage": negative,
        "target_margin": float(row.get("target_margin", 1.0)),
        "source_doc_id": source_id,
    }


def prompt_for_docs(docs: list[dict], triples_per_doc: int) -> str:
    compact_docs = []
    for doc in docs:
        text = doc.get("abstract") or doc.get("text") or doc.get("passage") or ""
        compact_docs.append(
            {
                "id": doc.get("id"),
                "title": doc.get("title", ""),
                "abstract": str(text)[:1800],
            }
        )
    return f"""
Create {triples_per_doc} contrastive reranking triples per abstract below.

Rules:
- query: realistic RAG user query about the abstract's technical contribution.
- positive_passage: a concise passage copied or lightly compressed from the abstract.
- hard_negative_passage: plausible and ML-related, but it must not answer the query.
- target_margin: use 1.0 unless the negative is extremely confusable, then use 0.5.
- Include source_doc_id.

Return a JSON array. Each item must have:
query, positive_passage, hard_negative_passage, target_margin, source_doc_id.

Abstracts:
{json.dumps(compact_docs, ensure_ascii=False, indent=2)}
""".strip()


def call_anthropic(client, model: str, docs: list[dict], triples_per_doc: int) -> list[dict]:
    message = client.messages.create(
        model=model,
        max_tokens=4096,
        temperature=0.4,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt_for_docs(docs, triples_per_doc)}],
    )
    text = "\n".join(block.text for block in message.content if getattr(block, "text", None))
    parsed = extract_json(text)
    normalized = []
    for row in parsed:
        normalized.append(normalize_triple(row, row.get("source_doc_id")))
    return normalized


def dry_run_triples(docs: list[dict], target: int) -> list[dict]:
    if not docs:
        raise ValueError("cannot generate dry-run triples from an empty corpus")

    rows = []
    for i in range(target):
        pos_doc = docs[i % len(docs)]
        neg_doc = docs[(i * 7 + 3) % len(docs)]
        pos_text = pos_doc.get("abstract") or pos_doc.get("text")
        neg_text = neg_doc.get("abstract") or neg_doc.get("text")
        title = pos_doc.get("title", "the paper")
        rows.append(
            {
                "query": f"What method or finding is introduced by {title}?",
                "positive_passage": str(pos_text)[:700],
                "hard_negative_passage": str(neg_text)[:700],
                "target_margin": 1.0,
                "source_doc_id": pos_doc.get("id"),
            }
        )
    return rows


def main(args: argparse.Namespace) -> None:
    docs = read_jsonl(args.corpus)
    if not docs:
        raise SystemExit(f"No documents found in corpus: {args.corpus}")

    random.seed(args.seed)
    random.shuffle(docs)
    if args.overwrite and args.output.exists():
        args.output.unlink()

    if args.dry_run:
        append_jsonl(args.output, dry_run_triples(docs, args.target_triples))
        print(f"Wrote {args.target_triples} dry-run triples to {args.output}")
        return

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("Set ANTHROPIC_API_KEY or use --dry-run.")

    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    written = 0
    progress = tqdm(total=args.target_triples, desc="synthetic triples")
    while written < args.target_triples:
        batch_docs = random.sample(docs, k=min(args.batch_docs, len(docs)))
        try:
            triples = call_anthropic(client, args.model, batch_docs, args.triples_per_doc)
            remaining = args.target_triples - written
            triples = triples[:remaining]
            append_jsonl(args.output, triples)
            written += len(triples)
            progress.update(len(triples))
        except Exception as exc:
            print(f"generation failed; retrying after backoff: {exc}")
            time.sleep(args.retry_sleep)
    progress.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate contrastive triples with Anthropic.")
    parser.add_argument("--corpus", type=Path, default=Path("data/ml_abstracts.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_triples.jsonl"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--target-triples", type=int, default=5000)
    parser.add_argument("--batch-docs", type=int, default=5)
    parser.add_argument("--triples-per-doc", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
