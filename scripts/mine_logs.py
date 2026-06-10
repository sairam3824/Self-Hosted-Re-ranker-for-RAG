#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path


def text_of(candidate: dict | str) -> str:
    if isinstance(candidate, str):
        return candidate
    return str(candidate.get("text") or candidate.get("passage") or candidate.get("content") or "")


def id_of(candidate: dict | str, fallback: int) -> str:
    if isinstance(candidate, str):
        return str(fallback)
    return str(candidate.get("id") or candidate.get("doc_id") or fallback)


def is_clicked(candidate: dict | str, clicked_ids: set[str]) -> bool:
    if isinstance(candidate, dict) and candidate.get("clicked") is True:
        return True
    return id_of(candidate, -1) in clicked_ids


def mine(input_path: Path, output_path: Path, max_negatives_per_query: int) -> int:
    written = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open() as source, output_path.open("w") as sink:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            query = row["query"]
            candidates = row.get("retrieved") or row.get("candidates") or row.get("passages") or []
            clicked_ids = {str(value) for value in row.get("clicked_doc_ids", [])}
            positives = [candidate for candidate in candidates if is_clicked(candidate, clicked_ids)]
            negatives = [candidate for candidate in candidates if not is_clicked(candidate, clicked_ids)]
            if not positives or not negatives:
                continue
            positive = positives[0]
            for negative in negatives[:max_negatives_per_query]:
                sink.write(
                    json.dumps(
                        {
                            "query": query,
                            "positive_passage": text_of(positive),
                            "hard_negative_passage": text_of(negative),
                            "target_margin": 1.0,
                            "source": "logs",
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                written += 1
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine query/click logs into reranker triples.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL logs file.")
    parser.add_argument("--output", type=Path, default=Path("data/mined_triples.jsonl"))
    parser.add_argument("--max-negatives-per-query", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    count = mine(args.input, args.output, args.max_negatives_per_query)
    print(f"Wrote {count} triples to {args.output}")
