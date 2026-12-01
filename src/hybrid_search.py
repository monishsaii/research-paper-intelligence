from collections import defaultdict

from sentence_transformers import SentenceTransformer
from qdrant_client import models

from src.vector_store import client, COLLECTION
from src.lexical_search import LexicalSearch

class HybridRetriever:

    def __init__(self):

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2",
            device = "cpu"
        )

        self.lexical = LexicalSearch(
            "data/processed/chunks.json"
        )

    def dense_search(
            self, query, top_k = 10, source = None
    ):
        vector = self.model.encode(
            query,
            normalize_embeddings = True
        )

        query_filter = None

        if source:
            query_filter = models.Filter(
                must = [
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(
                            value=source
                        )
                    )
                ]
            )

        response = client.query_points(
            collection_name=COLLECTION,
            query=vector.tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True
        )

        return [
            {
                "chunk_id": p.payload["chunk_id"],
                "score": p.score,
                "payload": p.payload
            }
            for p in response.points
        ]


    def search(
            self,
            query,
            top_k=None,
            candidate_k=20,
            source=None
    ):
        """Fuse dense and BM25 results with RRF.

        Returns the union of each retriever's top ``candidate_k``
        ordered by RRF score. ``top_k=None`` keeps the whole union,
        which is what a downstream reranker should see: truncating
        the RRF list drops chunks that only one retriever ranked
        highly, because RRF favours chunks present in both lists.
        """
        dense = self.dense_search(
            query, candidate_k, source
        )

        lexical = self.lexical.search(
            query, candidate_k, source 
        )

        scores = defaultdict(float)
        payloads = {}

        for ranking in [dense, lexical]:

            for rank, result in enumerate(
                ranking, start=1
            ):
                chunk_id = result["chunk_id"]

                scores[chunk_id] += 1 / (60 + rank)

                payloads[chunk_id] = result["payload"]

        ranked= sorted(
            scores,
            key=scores.get,
            reverse=True
        )

        return [
            {
                "chunk_id": chunk_id,
                "rrf_score": scores[chunk_id],
                "payload": payloads[chunk_id]
            }
            for chunk_id in ranked[:top_k]
        ]