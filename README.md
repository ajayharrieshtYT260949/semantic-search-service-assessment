# Semantic Search Service Assessment

A four-task project demonstrating semantic embeddings, document processing, vector databases, and a REST-based semantic search service.

## Technology Stack

- Python 3.14
- Sentence Transformers (all-MiniLM-L6-v2)
- NumPy and scikit-learn
- FAISS
- Qdrant
- FastAPI and Pydantic
- PyMuPDF and python-docx
- Pytest

## Project Structure

```text
semantic-search-service-assessment/
├── task-1-embeddings/
├── task-2-document-processing/
├── task-3-vector-databases/
├── task-4-api-service/
│   ├── app/
│   ├── tests/
│   ├── results/
│   ├── evaluate.py
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Task 1: Embeddings and Similarity

- Generated sentence embeddings using Sentence Transformers.
- Compared local embeddings with the Ollama embedding API.
- Implemented cosine similarity and compared results with scikit-learn.
- Generated a similarity matrix and identified similar sentence pairs.
- Demonstrated semantic search, duplicate detection, and KMeans clustering.
- Compared embedding dimensions and execution time.

## Task 2: Document Processing and Chunking

- Processed PDF, DOCX, and TXT documents.
- Extracted document text and metadata.
- Implemented fixed-size, sentence-based, and recursive chunking.
- Compared chunk sizes of 128, 256, 512, and 1024 words.
- Implemented stable chunk identifiers and idempotency checks.
- Evaluated retrieval using 10 queries.

## Task 3: Vector Search Databases

- Compared exact FAISS search with approximate HNSW search.
- Benchmarked 50,000 vectors with 128 dimensions and 100 queries.
- Exact average query time: 0.823 ms.
- HNSW average query time: 0.479 ms.
- HNSW Recall@10: 0.915.
- Implemented local Qdrant storage with cosine similarity and metadata filtering.
- Demonstrated upsert, filtering, and deletion.
- Compared PostgreSQL pgvector with Qdrant.

## Task 4: Semantic Search API

Implemented a FastAPI semantic search service using Sentence Transformers and FAISS.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check service health and model status |
| POST | `/search` | Search indexed documents |
| POST | `/documents` | Upload and index PDF, DOCX, or TXT files |

### Search Request

```json
{
  "query": "What are the software development practices?",
  "top_k": 3
}
```

The API uses the `X-API-Key` request header for authentication.

### Retrieval Evaluation

Evaluated 15 queries against expected document sources and pages.

| Metric | Baseline | Minimum score 0.15 |
|---|---:|---:|
| Hit@1 | 1.00 | 1.00 |
| Hit@3 | 1.00 | 1.00 |
| Hit@5 | 1.00 | 1.00 |
| MRR | 1.00 | 1.00 |

Both configurations achieved identical results on this controlled evaluation dataset. The baseline was selected because the score threshold did not improve the measured metrics.

### Automated Testing

Six automated API tests passed, covering:

- Health endpoint
- Successful semantic search
- API-key authentication
- Invalid top_k validation
- Short query validation
- TXT document upload

## Installation and Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Automated Tests

From the repository root:

```powershell
$env:SEARCH_API_KEY = "assessment-local-key"
pytest -v
```

## Run the API

Change into the Task 4 directory:

```powershell
cd task-4-api-service
$env:SEARCH_API_KEY = "assessment-local-key"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Swagger documentation:

http://127.0.0.1:8000/docs

## Run Retrieval Evaluation

Keep the API running and open another terminal at the repository root:

```powershell
python task-4-api-service\evaluate.py
```

Evaluation CSV and JSON results are saved in `task-4-api-service/results/`.

## Implementation Notes

- The embedding model is loaded once during API startup.
- The Task 4 FAISS index is built in memory from Task 2 chunks.
- Qdrant uses local persistent storage for Task 3.
- Evaluation metrics represent the supplied assessment documents and queries.
- The API key shown in the examples is for local assessment use. Configure a secure key for deployment.
