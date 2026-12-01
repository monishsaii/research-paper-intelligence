
import math


def evaluate_ranking(ranking, relevance, k=5):

    if k < 1:
        raise ValueError("k must be positive")

    ranking = list(dict.fromkeys(ranking))[:k]

    relevant = {
        doc_id
        for doc_id, grade in relevance.items()
        if grade > 0
    }

    hits = len(set(ranking) & relevant)

    precision = hits / k

    recall = (
        hits / len(relevant)
        if relevant else 0.0
    )

    rr = next(
        (
            1 / rank
            for rank, doc_id in enumerate(ranking, 1)
            if doc_id in relevant
        ),
        0.0
    )

    def dcg(grades):
        return sum(
            (2 ** grade - 1) / math.log2(rank + 1)
            for rank, grade in enumerate(grades, 1)
        )

    actual = [
        relevance.get(doc_id, 0)
        for doc_id in ranking
    ]

    ideal = sorted(
        relevance.values(),
        reverse=True
    )[:k]

    ideal_dcg = dcg(ideal)

    ndcg = (
        dcg(actual) / ideal_dcg
        if ideal_dcg else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "rr": rr,
        "ndcg": ndcg,
        "hit_rate": float(hits > 0)
    }
