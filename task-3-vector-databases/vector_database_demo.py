
import json
import time
import uuid
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from sklearn.metrics.pairwise import cosine_similarity


BASE = Path(__file__).parent
ROOT = BASE.parent
CHUNKS_FILE = ROOT / "task-2-document-processing" / "results" / "chunks.jsonl"
STORAGE = BASE / "qdrant_storage"
RESULTS = BASE / "results"
COLLECTION = "assessment_documents"

RESULTS.mkdir(exist_ok=True)


# ---------------------------------------------------------
# 1. FAISS: EXACT SEARCH VS APPROXIMATE HNSW
# ---------------------------------------------------------

def benchmark_faiss():
    print("\n--- FAISS BENCHMARK: 50,000 VECTORS ---")

    rng = np.random.default_rng(42)
    vector_count = 50_000
    dimensions = 128
    query_count = 100
    k = 10

    vectors = rng.random((vector_count, dimensions)).astype("float32")
    queries = rng.random((query_count, dimensions)).astype("float32")

    faiss.normalize_L2(vectors)
    faiss.normalize_L2(queries)

    # Exact nearest-neighbour search.
    exact_index = faiss.IndexFlatIP(dimensions)
    exact_index.add(vectors)

    start = time.perf_counter()
    _, exact_ids = exact_index.search(queries, k)
    exact_time = time.perf_counter() - start

    # Approximate nearest-neighbour search using HNSW.
    hnsw_index = faiss.IndexHNSWFlat(
        dimensions, 32, faiss.METRIC_INNER_PRODUCT
    )
    hnsw_index.hnsw.efConstruction = 100
    hnsw_index.hnsw.efSearch = 256
    hnsw_index.add(vectors)

    start = time.perf_counter()
    _, hnsw_ids = hnsw_index.search(queries, k)
    hnsw_time = time.perf_counter() - start

    recalls = []
    for exact, approximate in zip(exact_ids, hnsw_ids):
        recalls.append(
            len(set(exact.tolist()) & set(approximate.tolist())) / k
        )

    recall = float(np.mean(recalls))

    print(f"Vectors: {vector_count}")
    print(f"Dimensions: {dimensions}")
    print(f"Queries: {query_count}")
    print(f"Exact search time: {exact_time:.4f} seconds")
    print(f"HNSW search time: {hnsw_time:.4f} seconds")
    print(f"Exact average/query: {exact_time/query_count*1000:.3f} ms")
    print(f"HNSW average/query: {hnsw_time/query_count*1000:.3f} ms")
    print(f"HNSW Recall@10: {recall:.4f}")

    with open(RESULTS / "faiss_benchmark.json", "w") as f:
        json.dump({
            "vectors": vector_count,
            "dimensions": dimensions,
            "queries": query_count,
            "exact_seconds": exact_time,
            "hnsw_seconds": hnsw_time,
            "exact_recall": 1.0,
            "hnsw_recall_at_10": recall,
        }, f, indent=2)


# ---------------------------------------------------------
# 2. LOAD TASK 2 CHUNKS AND EMBED
# ---------------------------------------------------------

def load_chunks():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Task 2 chunks not found: {CHUNKS_FILE}"
        )

    return [
        json.loads(line)
        for line in CHUNKS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def point_uuid(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


# ---------------------------------------------------------
# 3. QDRANT COLLECTION AND INDEXING
# ---------------------------------------------------------

def qdrant_demo():
    print("\n--- QDRANT LOCAL VECTOR DATABASE ---")

    chunks = load_chunks()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    print("Documents/chunks:", len(chunks))
    print("Embedding shape:", vectors.shape)

    client = QdrantClient(path=str(STORAGE))

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE,
        ),
        hnsw_config=models.HnswConfigDiff(
            m=16,
            ef_construct=100,
        ),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=1,
        ),
    )

    # Payload indexes allow efficient metadata filtering.
    client.create_payload_index(
        collection_name=COLLECTION,
        field_name="doc_type",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=COLLECTION,
        field_name="page",
        field_schema=models.PayloadSchemaType.INTEGER,
    )
    client.create_payload_index(
        collection_name=COLLECTION,
        field_name="source",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    before = client.get_collection(COLLECTION)
    print("\n--- INDEX STATUS BEFORE INSERTION ---")
    print("Points:", before.points_count)
    print("Indexed vectors:", before.indexed_vectors_count)

    points = []

    for chunk, vector in zip(chunks, vectors):
        payload = {
            "source": chunk["source"],
            "page": chunk["page"],
            "section": chunk["section"],
            "created_at": chunk["created_at"],
            "chunk_index": chunk["chunk_index"],
            "doc_type": chunk["doc_type"],
            "text": chunk["text"],
        }

        points.append(
            models.PointStruct(
                id=point_uuid(chunk["id"]),
                vector=vector.tolist(),
                payload=payload,
            )
        )

    client.upsert(
        collection_name=COLLECTION,
        points=points,
        wait=True,
    )

    after = client.get_collection(COLLECTION)
    print("\n--- INDEX STATUS AFTER INSERTION ---")
    print("Points:", after.points_count)
    print("Indexed vectors:", after.indexed_vectors_count)

    # -----------------------------------------------------
    # 4. FILTERED SEARCH
    # -----------------------------------------------------

    query = "What are the company engineering procedures?"
    query_vector = model.encode(
        query, normalize_embeddings=True
    ).tolist()

    search_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="doc_type",
                match=models.MatchValue(value="PDF"),
            ),
            models.FieldCondition(
                key="page",
                range=models.Range(gte=3),
            ),
        ]
    )

    search_results = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=search_filter,
        limit=5,
        with_payload=True,
    ).points

    print("\n--- FILTERED SEARCH: PDF AND PAGE >= 3 ---")

    for result in search_results:
        print(
            f"Source: {result.payload['source']} | "
            f"Page: {result.payload['page']} | "
            f"Score: {result.score:.4f}"
        )
        print("Text:", result.payload["text"][:180])

    # -----------------------------------------------------
    # 5. UPSERT WITHOUT DUPLICATE GROWTH
    # -----------------------------------------------------

    client.upsert(
        collection_name=COLLECTION,
        points=points,
        wait=True,
    )

    count_after_reupsert = client.count(
        collection_name=COLLECTION,
        exact=True,
    ).count

    print("\n--- IDEMPOTENT UPSERT TEST ---")
    print("Original points:", len(points))
    print("Points after re-upsert:", count_after_reupsert)
    print("No duplicate growth:", count_after_reupsert == len(points))

    # -----------------------------------------------------
    # 6. DELETE BY SOURCE FILTER
    # -----------------------------------------------------

    delete_source = "security_guidelines.txt"

    client.delete(
        collection_name=COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=delete_source),
                    )
                ]
            )
        ),
        wait=True,
    )

    final_count = client.count(
        collection_name=COLLECTION,
        exact=True,
    ).count

    print("\n--- DELETE BY SOURCE ---")
    print("Deleted source:", delete_source)
    print("Points before deletion:", count_after_reupsert)
    print("Points after deletion:", final_count)

    with open(RESULTS / "qdrant_summary.json", "w") as f:
        json.dump({
            "original_chunks": len(chunks),
            "points_after_reupsert": count_after_reupsert,
            "deleted_source": delete_source,
            "points_after_deletion": final_count,
            "filtered_search_results": len(search_results),
        }, f, indent=2)

    client.close()


# ---------------------------------------------------------
# 7. DATABASE COMPARISON
# ---------------------------------------------------------

def print_comparison():
    print("""
--- PGVECTOR VS QDRANT ---

PGVECTOR:
1. PostgreSQL extension for storing and searching vectors.
2. Supports SQL, relational joins, transactions and filtering.
3. Useful when application data already lives in PostgreSQL.
4. Supports approximate indexes such as HNSW and IVFFlat.
5. Requires PostgreSQL administration and database configuration.

QDRANT:
1. Purpose-built vector database.
2. Provides vector similarity search and payload filtering.
3. Supports HNSW indexing and cosine similarity.
4. Provides local persistent storage and server deployment.
5. Useful for dedicated semantic-search and retrieval systems.

DECISION:
Qdrant is suitable for this assessment because it provides
dedicated vector retrieval, metadata filtering and local persistence.
PGVECTOR is attractive when relational SQL data and vectors
should be managed in the same PostgreSQL database.
""")


if __name__ == "__main__":
    print("TASK 3: VECTOR SEARCH DATABASES")

    print("""
ANN AND HNSW:
1. Approximate Nearest Neighbour search avoids comparing every vector.
2. HNSW builds a hierarchical graph of connected vector neighbours.
3. Upper graph layers enable large jumps across the search space.
4. Lower layers refine the search around likely nearest neighbours.
5. HNSW trades a small amount of recall for faster retrieval.
""")

    benchmark_faiss()
    qdrant_demo()
    print_comparison()

    print("\nTASK 3 COMPLETED")
