from __future__ import annotations

import requests


class FastAPIReranker:
    """Minimal LangChain-style document compressor.

    Pass an instance wherever your LangChain pipeline expects a callable that
    returns reranked documents. Keep metadata and page_content untouched.
    """

    def __init__(self, endpoint: str = "http://127.0.0.1:8000/rerank", top_k: int = 8):
        self.endpoint = endpoint
        self.top_k = top_k

    def compress_documents(self, documents, query: str):
        passages = [doc.page_content for doc in documents]
        response = requests.post(
            self.endpoint,
            json={"query": query, "passages": passages, "top_k": self.top_k},
            timeout=30,
        )
        response.raise_for_status()
        ranked = response.json()["results"]
        return [documents[item["index"]] for item in ranked]


# Example:
# retriever = vectorstore.as_retriever(search_kwargs={"k": 40})
# compressor = FastAPIReranker(top_k=8)
# docs = compressor.compress_documents(retriever.invoke(query), query)
