import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.ingestion import extract_pdf
from src.chunking import chunk_pages
from src.metadata import extract_metadata, build_metadata_chunks

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device = "cpu"
)

pages = extract_pdf("data/papers/sample.pdf")

chunks = chunk_pages(
    pages,
    model.tokenizer,
    chunk_size=200,
    overlap=40
)

metadata = extract_metadata(pages)

print("Metadata:", json.dumps(metadata, indent=2, ensure_ascii=False))

if pages:
    chunks = build_metadata_chunks(
        metadata,
        pages[0]["source"],
        model.tokenizer
    ) + chunks

print("Extracted pages: ", len(pages))
print("Total chunks: ", len(chunks))

if chunks:
    print("\nFirst chunk: ")
    print(json.dumps(chunks[0], indent = 2))

output = Path("data/processed/chunks.json")
output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(chunks, indent = 2, ensure_ascii = False),
    encoding = "utf-8"
)

print("\nChunks saved to: ", output)

assert all(
    chunk["token_count"] <= 200
    for chunk in chunks
)

assert all(
    chunk["text"].strip()
    for chunk in chunks
)

assert len({
    chunk["chunk_id"]
    for chunk in chunks
}) == len(chunks)

print("All validation checks passed.")

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    normalize_embeddings=True
)

query = "Is there a single right answer?"

query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

scores = embeddings @ query_embedding

best_index = scores.argmax()

print(chunks[best_index])
print("Similarity:", scores[best_index])