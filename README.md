# Self-Hosted Re-ranker for RAG

Fine-tune, evaluate, export, and serve a domain-specific cross-encoder re-ranker for Retrieval-Augmented Generation (RAG). The project gives you a full local workflow: generate or mine query/passage triples, train a compact re-ranker, compare ranking metrics, export to ONNX, and serve a `/rerank` API from FastAPI.

The default serving model is `cross-encoder/ms-marco-MiniLM-L-6-v2`, which is small enough for local experiments and useful as a baseline before training on your own domain data.

## Features

- FastAPI service with `/health` and `/rerank` endpoints.
- PyTorch and ONNX scoring backends.
- Synthetic triple generation from JSONL corpora.
- Click/log mining utility for production RAG logs.
- Pairwise MarginMSE training for cross-encoder re-rankers.
- Evaluation reports with `NDCG@10` and `MRR@10`.
- LangChain-style and LlamaIndex-style integration examples.
- Pytest and Ruff configuration for development.

## Repository Layout

```text
reranker_service/
  app.py                 FastAPI app and endpoint wiring
  scoring.py             PyTorch and ONNX scorer implementations
  schemas.py             Pydantic request/response models
  metrics.py             Ranking metric helpers

scripts/
  gen_synthetic.py       Generate synthetic training triples
  mine_logs.py           Convert RAG logs into training triples
  train_reranker.py      Fine-tune a cross-encoder
  eval.py                Evaluate models and write HTML/JSON reports
  export_onnx.py         Export a trained model to ONNX
  benchmark_latency.py   Compare PyTorch and ONNX latency

data/
  ml_abstracts.jsonl              Sample corpus
  hand_labeled_template.jsonl     Template for labeled eval rows
  synthetic_triples_sample.jsonl  Small example training file

examples/
  langchain_integration.py
  llamaindex_integration.py

tests/
  test_metrics.py
  test_schemas.py
```

## Requirements

- Python 3.10 or newer
- `pip`
- Optional: `ANTHROPIC_API_KEY` for non-dry-run synthetic data generation
- Optional: CUDA or Apple Silicon MPS for faster training/inference

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check .
```

Start the API with the default Hugging Face model:

```bash
uvicorn reranker_service.app:app --host 127.0.0.1 --port 8000
```

Check health:

```bash
curl http://127.0.0.1:8000/health
```

Send a re-ranking request:

```bash
curl -X POST http://127.0.0.1:8000/rerank \
  -H "Content-Type: application/json" \
  -d '{"query":"How do hard negatives improve reranking?","passages":["Hard negatives teach fine-grained relevance distinctions.","This passage is about image augmentation."],"top_k":2}'
```

## API

### `GET /health`

```json
{"status":"ok"}
```

### `POST /rerank`

Request:

```json
{
  "query": "How do hard negatives improve reranking?",
  "passages": [
    "Hard negatives teach fine-grained relevance distinctions.",
    "This passage is about image augmentation."
  ],
  "top_k": 2
}
```

Response:

```json
{
  "query": "How do hard negatives improve reranking?",
  "results": [
    {
      "rank": 1,
      "index": 0,
      "passage": "Hard negatives teach fine-grained relevance distinctions.",
      "score": 3.14
    }
  ]
}
```

Validation rules:

- `query` must contain non-whitespace text.
- `passages` must contain at least one non-blank passage.
- `top_k` is optional, must be at least `1`, and cannot exceed the number of passages.

## Serving Configuration

Use environment variables to choose the model and backend:

```text
RERANKER_MODEL       Hugging Face model name or local model directory
RERANKER_BACKEND     torch or onnx, default torch
RERANKER_DEVICE      Optional torch device, for example cpu, cuda, or mps
RERANKER_MAX_LENGTH  Token max length, default 512
```

Serve a trained PyTorch model:

```bash
RERANKER_MODEL=models/domain-minilm-reranker \
RERANKER_BACKEND=torch \
uvicorn reranker_service.app:app --host 127.0.0.1 --port 8000
```

Serve an ONNX model:

```bash
RERANKER_MODEL=models/domain-minilm-reranker-onnx \
RERANKER_BACKEND=onnx \
uvicorn reranker_service.app:app --host 127.0.0.1 --port 8000
```

## Training Workflow

### 1. Generate Triples

Dry-run generation uses the local sample corpus and does not call any API:

```bash
python scripts/gen_synthetic.py \
  --dry-run \
  --target-triples 200 \
  --output data/synthetic_triples.jsonl \
  --overwrite
```

For model-assisted generation, set your Anthropic key:

```bash
export ANTHROPIC_API_KEY=your_key_here
python scripts/gen_synthetic.py \
  --corpus data/ml_abstracts.jsonl \
  --output data/synthetic_triples.jsonl \
  --target-triples 5000 \
  --overwrite
```

Training triples are JSONL rows with this shape:

```json
{"query":"...","positive_passage":"...","hard_negative_passage":"...","target_margin":1.0}
```

### 2. Train

```bash
python scripts/train_reranker.py \
  --train-file data/synthetic_triples.jsonl \
  --output-dir models/domain-minilm-reranker \
  --epochs 3 \
  --batch-size 8 \
  --mixed-precision
```

The trainer saves the best checkpoint by held-out `NDCG@10`.

### 3. Evaluate

```bash
python scripts/eval.py \
  --model models/domain-minilm-reranker \
  --synthetic data/synthetic_triples.jsonl \
  --custom data/hand_labeled_template.jsonl \
  --output reports/eval.html \
  --metrics-json reports/metrics.json
```

For custom evaluation data, use JSONL rows with `query`, `passage`, and `label`. If repeated query text represents different evaluation groups, add `group_id` or `query_id` so metrics do not merge them.

### 4. Export to ONNX

```bash
python scripts/export_onnx.py \
  --model-dir models/domain-minilm-reranker \
  --output-dir models/domain-minilm-reranker-onnx
```

Benchmark PyTorch against ONNX:

```bash
python scripts/benchmark_latency.py \
  --torch-model models/domain-minilm-reranker \
  --onnx-model models/domain-minilm-reranker-onnx
```

## Mining Logs

`scripts/mine_logs.py` expects JSONL log rows like:

```json
{"query":"...","retrieved":[{"id":"d1","text":"...","clicked":true},{"id":"d2","text":"..."}],"clicked_doc_ids":["d1"]}
```

Convert logs to triples:

```bash
python scripts/mine_logs.py \
  --input data/rag_logs.jsonl \
  --output data/mined_triples.jsonl
```

For production data, keep original rank, retrieval score, timestamp, and source metadata outside the training triple if you need audits later. Use a small human-labeled validation set because click labels are noisy.

## Development

```bash
pytest
ruff check .
python -m compileall -q reranker_service scripts examples tests
```

Generated model files, reports, caches, local logs, and virtual environments are intentionally ignored by `.gitignore`.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
