from sentence_transformers import SentenceTransformer

from src.vector_store import(
    client,
    COLLECTION
)

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device = "cpu"
)

def search(query, top_k = 5):
    query_vector = model.encode(
        query,
        normalize_embeddings=True
    )

    response = client.query_points(
        collection_name = COLLECTION,
        query = query_vector.tolist(),
        limit = top_k,
        with_payload = True 
    )

    return response.points

while True:
    query = input("\nQuestion: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    results = search(query)

    for rank, point in enumerate(results, 1):
        
        payload = point.payload

        print(f"\nResult {rank}")
        print(f"Score: {point.score:.4f}")
        print(f"Source: {payload['source']}")
        print(f"Page: {payload['page']}")
        print(payload["text"][:400])