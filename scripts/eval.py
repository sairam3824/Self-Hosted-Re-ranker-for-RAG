#!/usr/bin/env python
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reranker_service.metrics import grouped_ranking_metrics
from reranker_service.scoring import TorchCrossEncoderScorer

BASELINES = {
    "fine_tuned": None,
    "bge-reranker-base": "BAAI/bge-reranker-base",
    "ms-marco-MiniLM-L-12": "cross-encoder/ms-marco-MiniLM-L-12-v2",
    "bge-reranker-large": "BAAI/bge-reranker-large",
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def triples_to_pairs(triples: list[dict]) -> list[dict]:
    rows = []
    for idx, item in enumerate(triples):
        group_id = f"synthetic-{idx}"
        rows.append(
            {
                "query": item["query"],
                "group_id": group_id,
                "passage": item["positive_passage"],
                "label": 1,
            }
        )
        rows.append(
            {
                "query": item["query"],
                "group_id": group_id,
                "passage": item["hard_negative_passage"],
                "label": 0,
            }
        )
    return rows


def load_labeled_pairs(path: Path) -> list[dict]:
    rows = []
    for row in read_jsonl(path):
        if row.get("label") is None:
            continue
        rows.append(
            {
                "query": row["query"],
                "group_id": row.get("group_id") or row.get("query_id") or row["query"],
                "passage": row["passage"],
                "label": float(row["label"]),
            }
        )
    return rows


def evaluate_pairs(
    model_name_or_path: str,
    pairs: list[dict],
    batch_size: int,
    device: str | None,
    max_length: int,
) -> dict:
    scorer = TorchCrossEncoderScorer(model_name_or_path, device=device, max_length=max_length)
    scored = []
    grouped: dict[str, list[dict]] = {}
    for row in pairs:
        grouped.setdefault(row["query"], []).append(row)

    for query, docs in tqdm(grouped.items(), desc=f"eval {model_name_or_path}"):
        passages = [doc["passage"] for doc in docs]
        scores = scorer.predict(query, passages, batch_size=batch_size)
        for doc, score in zip(docs, scores):
            scored.append({**doc, "score": float(score)})
    return grouped_ranking_metrics(scored, k=10, group_key="group_id")


def render_html(results: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    chart_rows = []
    for model_name, model_results in results["models"].items():
        synthetic = model_results.get("synthetic", {})
        custom = model_results.get("custom", {})
        rows.append(
            f"<tr><td>{html.escape(model_name)}</td>"
            f"<td>{synthetic.get('ndcg@10', 0):.4f}</td>"
            f"<td>{synthetic.get('mrr@10', 0):.4f}</td>"
            f"<td>{custom.get('ndcg@10', 0):.4f}</td>"
            f"<td>{custom.get('mrr@10', 0):.4f}</td></tr>"
        )
        chart_rows.append(
            {
                "name": model_name,
                "synthetic": synthetic.get("ndcg@10", 0),
                "custom": custom.get("ndcg@10", 0),
            }
        )

    bars = []
    for row in chart_rows:
        width = int(max(row["synthetic"], row["custom"]) * 100)
        bars.append(
            f"<div class='bar-row'><span>{html.escape(row['name'])}</span>"
            f"<div class='bar'><i style='width:{width}%'></i></div>"
            f"<b>{row['synthetic']:.3f}</b></div>"
        )

    output_path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Reranker Evaluation</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 40px; color: #172026; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 24px; }}
    th, td {{ border-bottom: 1px solid #d7dde2; padding: 10px; text-align: left; }}
    th {{ background: #f4f7f9; }}
    .bar-row {{ display: grid; grid-template-columns: 220px 1fr 70px; gap: 12px; align-items: center; margin: 10px 0; }}
    .bar {{ height: 18px; background: #edf1f4; border-radius: 4px; overflow: hidden; }}
    .bar i {{ display: block; height: 100%; background: #26736b; }}
    .meta {{ color: #52616b; }}
  </style>
</head>
<body>
  <h1>Reranker Evaluation</h1>
  <p class="meta">Synthetic queries: {results['datasets']['synthetic_queries']} · Custom labeled queries: {results['datasets']['custom_queries']}</p>
  <h2>NDCG@10 leaderboard</h2>
  {''.join(bars)}
  <table>
    <thead><tr><th>Model</th><th>Synthetic NDCG@10</th><th>Synthetic MRR@10</th><th>Custom NDCG@10</th><th>Custom MRR@10</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</body>
</html>
""",
        encoding="utf-8",
    )


def maybe_run_mteb(model_path: str, enabled: bool) -> dict | None:
    if not enabled:
        return None
    try:
        from sentence_transformers import CrossEncoder
        from sentence_transformers.cross_encoder.evaluation import CrossEncoderNanoBEIREvaluator

        model = CrossEncoder(model_path)
        evaluator = CrossEncoderNanoBEIREvaluator(["msmarco", "nfcorpus", "nq"])
        return evaluator(model)
    except Exception as exc:
        return {"error": str(exc)}


def main(args: argparse.Namespace) -> None:
    triples = read_jsonl(args.synthetic)
    if args.quick:
        triples = triples[: args.quick]
    synthetic_pairs = triples_to_pairs(triples)
    custom_pairs = load_labeled_pairs(args.custom)

    models = dict(BASELINES)
    models["fine_tuned"] = args.model
    if args.only_fine_tuned:
        models = {"fine_tuned": args.model}

    results = {
        "datasets": {
            "synthetic_pairs": len(synthetic_pairs),
            "synthetic_queries": len({row["query"] for row in synthetic_pairs}),
            "custom_pairs": len(custom_pairs),
            "custom_queries": len({row["query"] for row in custom_pairs}),
        },
        "models": {},
    }

    for label, model_path in models.items():
        try:
            model_results = {}
            if synthetic_pairs:
                model_results["synthetic"] = evaluate_pairs(
                    model_path, synthetic_pairs, args.batch_size, args.device, args.max_length
                )
            if custom_pairs:
                model_results["custom"] = evaluate_pairs(
                    model_path, custom_pairs, args.batch_size, args.device, args.max_length
                )
            if label == "fine_tuned":
                model_results["mteb_nanobeir"] = maybe_run_mteb(model_path, args.mteb_nanobeir)
            results["models"][label] = model_results
        except Exception as exc:
            if not args.skip_missing_models:
                raise
            results["models"][label] = {"error": str(exc)}

    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_html(results, args.output)
    print(f"Wrote {args.metrics_json} and {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate reranker models and write an HTML report.")
    parser.add_argument("--model", default="models/domain-minilm-reranker")
    parser.add_argument("--synthetic", type=Path, default=Path("data/synthetic_triples.jsonl"))
    parser.add_argument("--custom", type=Path, default=Path("data/hand_labeled_template.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("reports/eval.html"))
    parser.add_argument("--metrics-json", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--device", default=None)
    parser.add_argument("--quick", type=int, default=0, help="Evaluate only the first N triples.")
    parser.add_argument("--only-fine-tuned", action="store_true")
    parser.add_argument("--skip-missing-models", action="store_true")
    parser.add_argument("--mteb-nanobeir", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
