from __future__ import annotations

import requests


class FastAPIRerankPostprocessor:
    """Small LlamaIndex node postprocessor wrapper for the FastAPI reranker."""

    def __init__(self, endpoint: str = "http://127.0.0.1:8000/rerank", top_k: int = 8):
        self.endpoint = endpoint
        self.top_k = top_k

    def postprocess_nodes(self, nodes, query_bundle=None):
        query = query_bundle.query_str if query_bundle is not None else ""
        passages = [node.node.get_content() for node in nodes]
        response = requests.post(
            self.endpoint,
            json={"query": query, "passages": passages, "top_k": self.top_k},
            timeout=30,
        )
        response.raise_for_status()
        ranked = response.json()["results"]
        output = []
        for item in ranked:
            node = nodes[item["index"]]
            node.score = item["score"]
            output.append(node)
        return output


# Example:
# query_engine = index.as_query_engine(
#     similarity_top_k=40,
#     node_postprocessors=[FastAPIRerankPostprocessor(top_k=8)],
# )
