from time import perf_counter

from src.hybrid_search import HybridRetriever
from src.reranker import Reranker


class RetrievalPipeline:
    
    def __init__(self):
        self.retriever = HybridRetriever()
        self.reranker = Reranker()

    def search(
            self,
            query, 
            top_k=5,
            candidate_k=20,
            source=None,
            min_score=None
    ):

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not 1 <= top_k <= candidate_k:
            raise ValueError("Invalid retrieval limits.")

        start = perf_counter()

        # Rerank the full union of each retriever's top candidate_k
        # (up to 2 * candidate_k chunks) rather than an RRF-truncated
        # list, so a chunk ranked highly by only one retriever is kept.
        candidates = self.retriever.search(
            query=query,
            top_k=None,
            candidate_k=candidate_k,
            source=source
        )

        retrieval_time = perf_counter() - start
        rerank_start = perf_counter()

        results = self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=top_k
        )

        rerank_time = perf_counter() - rerank_start

        # Drop chunks the cross-encoder judges irrelevant, so an
        # off-topic query yields no evidence instead of top-k noise.
        if min_score is not None:
            results = [
                r for r in results
                if r["rerank_score"] >= min_score
            ]

        return {
            "results": results,
            "candidate_count": len(candidates),
            "retrieval_ms": retrieval_time * 1000,
            "rerank_ms": rerank_time * 1000
        }