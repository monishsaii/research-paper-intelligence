
from src.retrieval import RetrievalPipeline

pipeline = RetrievalPipeline()

while True:

    query = input("\nQuestion: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    response = pipeline.search(
        query=query,
        top_k=5,
        candidate_k=20
    )

    print(
        f"\nCandidates: "
        f"{response['candidate_count']}"
    )

    print(
        f"Retrieval: "
        f"{response['retrieval_ms']:.2f} ms"
    )

    print(
        f"Reranking: "
        f"{response['rerank_ms']:.2f} ms"
    )

    for rank, result in enumerate(
        response["results"], 1
    ):

        payload = result["payload"]

        print(f"\nRank {rank}")
        print(f"RRF: {result['rrf_score']:.5f}")
        print(f"Rerank: {result['rerank_score']:.4f}")
        print(f"Source: {payload['source']}")
        print(f"Page: {payload['page']}")
        print(payload["text"][:400])
