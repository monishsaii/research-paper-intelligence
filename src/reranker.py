from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(self):
        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            device="cpu",
            max_length=512
        )

    def rerank(self, query, candidates, top_k = 5):

        if not candidates:
            return []

        pairs = [
            (query, candidate["payload"]["text"])
            for candidate in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=True
        )

        ranked = []

        for candidate, score in zip(
            candidates, scores
        ):
            ranked.append({
                **candidate,
                "rerank_score": float(score)
            })

        ranked.sort(
            key=lambda item:item["rerank_score"],
            reverse=True
        )

        return ranked[:top_k]
