
import time
import requests
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from sklearn.cluster import KMeans


# --------------------------------------------------
# 1. SAMPLE SENTENCES
# --------------------------------------------------

sentences = [
    "Employees can apply for annual leave through the HR portal.",
    "Staff members receive paid vacation days every year.",
    "The company provides health insurance to all employees.",
    "Medical coverage includes hospital and emergency expenses.",
    "Customers must pay invoices within thirty days.",
    "The finance department prepares monthly financial reports.",
    "The accounting team manages company budgets and expenses.",
    "Python developers build scalable software applications.",
    "Software engineers develop secure web applications.",
    "Cloud computing helps businesses scale their infrastructure."
]

topics = [
    "HR", "HR", "HR",
    "HR",
    "Finance", "Finance", "Finance",
    "Technology", "Technology", "Technology"
]


# --------------------------------------------------
# 2. CUSTOM COSINE SIMILARITY
# --------------------------------------------------

def cosine_similarity(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


print("\n--- CUSTOM COSINE SIMILARITY ---")

tests = [
    ([1, 2, 3], [2, 4, 6]),
    ([1, 0], [0, 1]),
    ([1, 0], [-1, 0])
]

for a, b in tests:
    print(f"{a} vs {b} -> {cosine_similarity(a, b):.1f}")


# Compare with scikit-learn
print("\n--- SCIKIT-LEARN COMPARISON ---")

for a, b in tests:
    result = sklearn_cosine(
        np.array(a).reshape(1, -1),
        np.array(b).reshape(1, -1)
    )[0][0]

    print(f"{a} vs {b} -> {result:.1f}")


# --------------------------------------------------
# 3. LOCAL SENTENCE TRANSFORMER EMBEDDINGS
# --------------------------------------------------

print("\n--- LOCAL EMBEDDING MODEL ---")

start = time.perf_counter()

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

model_load_time = time.perf_counter() - start

start = time.perf_counter()

embeddings = model.encode(
    sentences,
    convert_to_numpy=True,
    normalize_embeddings=True
)

local_time = time.perf_counter() - start

print("Model: all-MiniLM-L6-v2")
print("Embedding shape:", embeddings.shape)
print("Dimensions:", embeddings.shape[1])
print(f"Model loading time: {model_load_time:.3f} seconds")
print(f"Encoding time: {local_time:.4f} seconds")


# --------------------------------------------------
# 4. OLLAMA EMBEDDING API
# --------------------------------------------------

print("\n--- OLLAMA EMBEDDING API ---")

start = time.perf_counter()

response = requests.post(
    "http://localhost:11434/api/embed",
    json={
        "model": "nomic-embed-text",
        "input": sentences
    },
    timeout=180
)

response.raise_for_status()

ollama_embeddings = np.array(
    response.json()["embeddings"],
    dtype=np.float32
)

ollama_time = time.perf_counter() - start

print("Model: nomic-embed-text")
print("Embedding shape:", ollama_embeddings.shape)
print("Dimensions:", ollama_embeddings.shape[1])
print(f"API execution time: {ollama_time:.4f} seconds")


# --------------------------------------------------
# 5. TIME COMPARISON
# --------------------------------------------------

print("\n--- MODEL COMPARISON ---")

print(f"MiniLM local encoding: {local_time:.4f} seconds")
print(f"Ollama API embedding: {ollama_time:.4f} seconds")


# --------------------------------------------------
# 6. SIMILARITY MATRIX
# --------------------------------------------------

print("\n--- SIMILARITY MATRIX ---")

similarity_matrix = sklearn_cosine(embeddings)

print(np.round(similarity_matrix, 2))

np.savetxt(
    "task-1-embeddings/results/similarity_matrix.csv",
    similarity_matrix,
    delimiter=",",
    fmt="%.4f"
)


# --------------------------------------------------
# 7. TOP 3 MOST SIMILAR PAIRS
# --------------------------------------------------

print("\n--- TOP 3 SIMILAR PAIRS ---")

pairs = []

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        pairs.append(
            (similarity_matrix[i][j], i, j)
        )

pairs.sort(reverse=True)

for score, i, j in pairs[:3]:
    print(f"\nSimilarity: {score:.4f}")
    print("Sentence 1:", sentences[i])
    print("Sentence 2:", sentences[j])


# --------------------------------------------------
# 8. SEMANTIC SEARCH - THREE QUERIES
# --------------------------------------------------

print("\n--- SEMANTIC SEARCH ---")

queries = [
    "How can workers request vacation?",
    "What medical benefits does the company offer?",
    "Who manages financial records and budgets?"
]

for query in queries:
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    scores = sklearn_cosine(
        query_embedding,
        embeddings
    )[0]

    best_indices = np.argsort(scores)[::-1][:3]

    print(f"\nQuery: {query}")

    for index in best_indices:
        print(
            f"Score: {scores[index]:.4f} | "
            f"{sentences[index]}"
        )


# --------------------------------------------------
# 9. DUPLICATE DETECTION
# --------------------------------------------------

print("\n--- DUPLICATE DETECTION ---")

threshold = 0.80

duplicates_found = 0

for score, i, j in pairs:
    if score >= threshold:
        duplicates_found += 1

        print(f"\nDuplicate similarity: {score:.4f}")
        print(sentences[i])
        print(sentences[j])

if duplicates_found == 0:
    print("No duplicate pairs found above threshold.")

print("Duplicate threshold:", threshold)


# --------------------------------------------------
# 10. SEMANTICALLY SIMILAR SENTENCES
#     WITH NO COMMON MEANINGFUL WORDS
# --------------------------------------------------

print("\n--- NO COMMON MEANINGFUL WORDS EXAMPLE ---")

first = "A physician treats sick patients in a hospital."
second = "Doctors care for ill people at a medical center."

pair_embeddings = model.encode(
    [first, second],
    normalize_embeddings=True
)

score = cosine_similarity(
    pair_embeddings[0],
    pair_embeddings[1]
)

print("Sentence 1:", first)
print("Sentence 2:", second)
print(f"Semantic similarity: {score:.4f}")
print("The sentences express a similar meaning using different vocabulary.")


# --------------------------------------------------
# 11. K-MEANS CLUSTERING
# --------------------------------------------------

print("\n--- K-MEANS CLUSTERING ---")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster_ids = kmeans.fit_predict(embeddings)

cluster_names = {}

for cluster_id in range(3):
    indices = np.where(cluster_ids == cluster_id)[0]

    majority_topic = max(
        set(topics[i] for i in indices),
        key=lambda topic: sum(
            topics[i] == topic for i in indices
        )
    )

    cluster_names[cluster_id] = majority_topic


for cluster_id in range(3):
    print(f"\nCluster: {cluster_names[cluster_id]}")

    for i in range(len(sentences)):
        if cluster_ids[i] == cluster_id:
            print("-", sentences[i])


# --------------------------------------------------
# 12. LOCAL VS API MODEL DECISION
# --------------------------------------------------

print("\n--- MODEL SELECTION ---")

print("""
1. Local models provide better data privacy and offline access.
2. API models reduce local infrastructure and maintenance requirements.
3. Local models avoid per-request API charges but consume local resources.
4. API models are useful when scalability and managed infrastructure matter.
""")

print("--- TASK 1 COMPLETED ---")
