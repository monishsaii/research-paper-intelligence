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
- FastAPI service with asynchronous request handling, Redis response caching, and bounded pipeline concurrency.
- Evaluation scripts for retrieval quality and abstention, with a golden dataset and benchmark output.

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
    K --> L[Grounded answer or abstention]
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
| Cache infrastructure | Redis (response cache) |
| Infrastructure | Docker Compose |

## Project structure

Repository structure:

```text
research-paper-intelligence/
├── README.md
├── .gitignore
├── api.py
├── ask.py
├── compose.yaml
├── index_documents.py
├── main.py
├── requirements.txt
├── search.py
├── evaluation/
│   ├── evaluate.py
│   ├── evaluate_abstention.py
│   ├── golden.json
│   ├── metrics.py
│   └── results/benchmark.json
└── src/
    ├── __init__.py
    ├── cache.py
    ├── chunking.py
    ├── context_builder.py
    ├── generator.py
    ├── hybrid_search.py
    ├── ingestion.py
    ├── lexical_search.py
    ├── metadata.py
    ├── rag.py
    ├── reranker.py
    ├── retrieval.py
    ├── service.py
    └── vector_store.py
```

## Getting started

### Prerequisites

- Python (dependencies are currently unpinned; use a compatible version)
- Docker and Docker Compose
- Ollama
- Sufficient RAM or GPU memory for the local generation model

### 1. Clone the repository and install dependencies

```powershell
git clone https://github.com/monishsaii/research-paper-intelligence.git
cd research-paper-intelligence
```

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

The benchmark PDF is not bundled with the repository. Download the institute-hosted copy to the exact path expected by `main.py`.

**Windows (PowerShell):**

```powershell
New-Item -ItemType Directory -Force data/papers
Invoke-WebRequest -Uri "https://ikit.org/fulltext/1992_Text-based.pdf" -OutFile "data/papers/sample.pdf"
python main.py
python index_documents.py
```

**Linux / macOS:**

```bash
mkdir -p data/papers
curl --fail --location https://ikit.org/fulltext/1992_Text-based.pdf -o data/papers/sample.pdf
python main.py
python index_documents.py
```

Alternatively, download the PDF manually and save it as `data/papers/sample.pdf`. Use documents you have permission to process. Ingestion generates `data/processed/chunks.json`; indexing loads the chunks into Qdrant. Both the PDF and generated chunks are excluded from Git.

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

Open http://localhost:8000/docs for interactive API documentation.

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Basic application liveness check |
| POST | `/api/ask` | Submit a research question with an optional source |

Example (PowerShell):

```powershell
Invoke-RestMethod -Uri http://localhost:8000/health
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/ask -ContentType 'application/json' -Body (@{question='Who authored the paper?'; source='sample.pdf'} | ConvertTo-Json)
```

The request accepts a question of 1–2,000 characters and an optional `source` string. Whitespace-only questions are rejected. The API initializes `RAGService` once during application startup. The `/health` route reports liveness only, not dependency readiness.

### Generation configuration

| Setting | Value |
|---|---|
| Model | `qwen2.5:7b` |
| Ollama endpoint | `http://localhost:11434` |
| Timeout | 120 seconds |
| Temperature | 0.1 |
| Context window | 8192 tokens |
| Generation limit | 1024 tokens |

The generator uses a Pydantic JSON schema with `answer`, `citations`, and `insufficient_evidence` fields. The prompt requests inline citations and treats document content as untrusted evidence. These constraints reduce risk but do not guarantee factual accuracy or prompt-injection resistance.

## API service and caching

The service initializes a single RAG pipeline at application startup. Redis cache lookups and synchronous pipeline calls are offloaded using `asyncio.to_thread()`. An `asyncio.Semaphore(1)` limits concurrent pipeline executions per service instance. Cache keys incorporate the question, source, local single-user scope, index version and pipeline version. Successful results are cached; Redis operation failures are handled without preventing inference. Responses include a `cache_hit` flag.

The current index and pipeline version keys are fixed at `v1`; change the relevant version or invalidate stale cache entries when rebuilding the index or changing pipeline behavior. This is a local single-user service, not an authenticated multi-tenant deployment.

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

Run the included evaluation scripts from the repository root:

```bash
python -m evaluation.evaluate
python -m evaluation.evaluate_abstention
```

The repository contains `evaluation/golden.json` and `evaluation/results/benchmark.json`.

### Benchmark dataset

Scardamalia, M., & Bereiter, C. (1992). *Text-Based and Knowledge-Based Questioning by Children*. Cognition and Instruction, 9(3), 177–199.

- [Paper download (author/institute-hosted copy)](https://ikit.org/fulltext/1992_Text-based.pdf)
- [Publication DOI](https://doi.org/10.1207/s1532690xci0903_1)

The paper is not redistributed in this repository. Download the same text version, save it as `data/papers/sample.pdf`, and regenerate the chunks and index before running the evaluation. The golden dataset and benchmark output are retained for reproducibility. Different PDF versions or chunking settings may change evidence IDs and results.

### Retrieval benchmark

Local retrieval evaluation on 31 questions over `sample.pdf`, with K=5 for each strategy (higher is better except latency):

| Metric | Dense | Hybrid | Hybrid + reranking |
|---|---:|---:|---:|
| Precision | 0.2065 | 0.2323 | **0.2903** |
| Recall | 0.5011 | 0.5952 | **0.7763** |
| F1 | 0.2801 | 0.3198 | **0.4037** |
| Mean reciprocal rank (MRR) | 0.5118 | 0.6516 | **0.8978** |
| nDCG | 0.4136 | 0.5359 | **0.7892** |
| Hit rate | 70.97% | 77.42% | **93.55%** |
| Median latency (ms) | **2061.37** | 2067.23 | 2672.49 |

Compared with dense retrieval, the reranked pipeline improved recall by 54.9%, MRR by 75.4%, and nDCG by 90.8% (relative improvements). Hit rate increased by 22.58 percentage points (22/31 to 29/31 questions), with a 29.6% increase in median retrieval latency. The reranked strategy missed Q003 and Q008.

### Answer-versus-abstain evaluation

| Outcome | Count |
|---|---:|
| Correct answer action | 31 |
| Correct abstention | 4 |
| False abstention | 0 |
| Unsupported answer action | 0 |
| System error | 0 |
| Total | 35 |

All 35 answer-versus-abstain decisions were correct on this evaluation set. This measures decision accuracy, not factual answer accuracy, citation correctness, or hallucination rate.

**Benchmark scope:** These are reported results from the project's local evaluation. The retrieval benchmark covers one paper and 31 questions at K=5. Evaluation hardware and independence of the test questions from development have not been confirmed. Latency is retrieval benchmark latency, not end-to-end generation latency. Results should not be generalized to unseen research papers without further evaluation.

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
- Broader held-out evaluation, answer faithfulness and citation correctness tests, improved PDF layout handling and deployment hardening are recommended next steps.
- Python dependencies and the Qdrant Docker image are not pinned; exact reproduction across environments is not guaranteed.

## Repository contents and data

The source code, evaluation labels and reported benchmark results are tracked. PDFs, generated chunks, local environments and database storage are excluded. Qdrant and Redis use Docker named volumes and bind to localhost.

## Author

Monish Sai

GitHub: https://github.com/monishsaii
