import json
import uuid

from pathlib import Path
from sentence_transformers import SentenceTransformer
from qdrant_client import models

from src.vector_store import(
    client,
    COLLECTION,
    initialize_collection
)

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device = "cpu"
)

initialize_collection()

chunks = json.loads(
    Path("data/processed/chunks.json")
    .read_text(encoding="utf-8")
)

if not chunks:
    raise ValueError("No chunks available.")

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    batch_size = 32,
    normalize_embeddings=True,
    show_progress_bar=True
)

points = []

for chunk, embedding in zip(chunks, embeddings):
    
    point_id = str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        chunk["chunk_id"]
    ))

    points.append(
        models.PointStruct(
            id = point_id,
            vector = embedding.tolist(),
            payload = chunk
        )
    )

client.upsert(
    collection_name=COLLECTION,
    points=points,
    wait=True
)

print(f"Indexed {len(points)} chunks.")