# Research Paper Intelligence

A local-first Retrieval-Augmented Generation (RAG) system for querying research papers using evidence retrieved from PDF documents. The project combines semantic and lexical retrieval, cross-encoder reranking, and local LLM inference to produce source-grounded answers.

## Features

- PDF text extraction and page-aware document metadata using PyMuPDF.
- Document chunking and dense embeddings using Sentence Transformers.
- Vector indexing and semantic search using Qdrant.
- BM25 lexical retrieval and Reciprocal Rank Fusion (RRF) for hybrid search.
- Cross-encoder reranking using MS MARCO MiniLM.
- Context construction and source-grounded answer generation using Ollama.
- Citation validation and abstention when sufficient evidence is unavailable.
- FastAPI service and Redis response caching.
- Chapter 14 design includes asynchronous request handling, concurrency limits, timeouts, retries, observability, tenant filtering and rate limiting. Verify these controls in the implementation before relying on them in production.

## Architecture

```mermaid
flowchart TD
    A[Research paper PDFs] --> B[PDF extraction and chunking]
    B --> C[Dense embeddings]
    C --> D[Qdrant vector index]
    B --> E[BM25 lexical index]
    Q[User question] --> F[Hybrid retrieval]
    D --> F
    E --> F
    F --> G[Reciprocal Rank Fusion]
    G --> H[Cross-encoder reranking]
    H --> I[Context construction]
    I --> J[Local LLM via Ollama]
    J --> K[Citation validation]
    K --> L[Grounded answer]
```

## Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| PDF parsing | PyMuPDF |
| Embeddings | Sentence Transformers, MiniLM |
| Vector database | Qdrant |
| Lexical retrieval | BM25 |
| Fusion | Reciprocal Rank Fusion |
| Reranking | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Generation | Ollama, Qwen2.5 7B |
| API | FastAPI, Uvicorn |
| Cache | Redis |
| Infrastructure | Docker Compose |

## Project structure

Expected layout through Chapter 14 (adjust paths if your implementation differs):

```text
research-paper-intelligence/
├── data/
│   ├── papers/
│   └── processed/
│       └── chunks.json
├── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── vector_store.py
│   ├── lexical_search.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── retrieval.py
│   ├── context_builder.py
│   ├── generator.py
│   ├── rag.py
│   ├── cache.py
│   └── service.py
├── main.py
├── index_documents.py
├── search.py
├── ask.py
├── api.py
├── compose.yaml
├── requirements.txt
└── README.md
```

## Getting started

### Prerequisites

- Python (use the version compatible with the pinned dependencies)
- Docker and Docker Compose
- Ollama
- Sufficient RAM or GPU memory for the local generation model

### 1. Install dependencies

From the repository root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

### 2. Start infrastructure

```bash
docker compose up -d
docker compose ps
```

### 3. Prepare the local LLM

```bash
ollama pull qwen2.5:7b
ollama list
```

Ensure the Ollama server is running. If it is not already running, use `ollama serve` in a separate terminal.

### 4. Ingest and index documents

Place PDFs you have permission to process in `data/papers/`.

```bash
python main.py
python index_documents.py
```

Inspect the vector collection at http://localhost:6333/dashboard if using the default local Qdrant port.

### 5. Test retrieval and generation

```bash
python search.py
python ask.py
```

Example questions:

- Who authored the paper?
- What research problem does the paper address?
- What methodology is used?
- What conclusions do the authors draw?
- What limitations are discussed?

For unsupported questions, the intended behavior is to abstain rather than invent an answer.

### 6. Start the API

```bash
python -m uvicorn api:app --reload
```

Open http://localhost:8000/docs to inspect the actual API routes and request schemas. The route names and payloads depend on the implementation.

## How retrieval works

1. Dense retrieval identifies passages with semantic similarity to the question.
2. BM25 retrieves passages containing relevant terms, including names and technical keywords.
3. Reciprocal Rank Fusion combines the ranked retrieval results.
4. A cross-encoder scores query-passage pairs and reranks candidate passages.
5. The highest-ranked passages are assembled into a bounded context for generation.
6. The language model generates an answer using the supplied context; citation checks are intended to reject unsupported references.

## Evaluation

Evaluate the system using a fixed set of questions and manually verified paper passages. Recommended measurements include:

| Metric | Purpose |
|---|---|
| Recall@K | Whether relevant evidence is retrieved |
| MRR | Rank of the first relevant result |
| Citation accuracy | Whether citations point to supporting passages |
| Answer faithfulness | Whether answers are supported by the retrieved evidence |
| Abstention accuracy | Whether unsupported questions are rejected |
| Latency | End-to-end and component-level response times |

No benchmark results are claimed here; run the evaluation before reporting performance numbers.

## Troubleshooting

- **Qdrant or Redis connection failure:** run `docker compose ps` and inspect `docker compose logs`.
- **Ollama unavailable:** check `ollama list` and whether the server is listening on the configured port.
- **Reranker model download fails:** confirm the model identifier is `cross-encoder/ms-marco-MiniLM-L6-v2`.
- **Invalid source references:** inspect retrieved chunks, reranked results, context metadata, raw model output and citation validation before changing models or chunk sizes.
- **Slow inference:** inspect model loading, context length, device placement and GPU memory usage.

## Limitations and future work

- PDF extraction quality can vary with scanned documents, tables, equations and multi-column layouts.
- Retrieval may miss relevant evidence; citations alone do not guarantee factual correctness.
- Local inference performance depends on available hardware.
- Formal evaluation, integration tests, improved PDF layout handling and deployment hardening are recommended next steps.

## Author

Monish Sai

GitHub: https://github.com/monishsaii
