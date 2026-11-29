from qdrant_client import QdrantClient, models

COLLECTION = "research_papers"
DIMENSIONS = 384

client = QdrantClient(
    url="http://localhost:6333"
)

def initialize_collection():

    if not client.collection_exists(COLLECTION):

        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=DIMENSIONS,
                distance=models.Distance.COSINE
            )
        )

        print("Collection created.")

    else:
        print("Collection already exists.")
