import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

# Load chunks
with open("document_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Load vector store
embeddings = np.load("vector_store.npy")

print("Chunks Loaded:", len(chunks))
print("Vector Store Loaded Successfully!")

queries = [
    "what is agi",
    "what is self driving",
    "who created you",
    "what is automation",
    "memory management",
    "agentic ai",
    "what is siri",
    "how were you created",
    "workflow automation",
    "react framework"
]

correct = 0

print("\nRETRIEVAL EVALUATION")
print("=" * 80)

for query in queries:

    query_embedding = model.encode([query])

    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    best = np.argmax(scores)

    print("\nQuery:", query)
    print("Top Retrieved Question:")
    print(chunks[best]["question"])
    print("Similarity Score:",
          round(scores[best], 4))

    # Threshold-based relevance
    if scores[best] >= 0.50:
        correct += 1

    print("=" * 80)

accuracy = (correct / len(queries)) * 100

print("\nQueries Tested:", len(queries))
print("Relevant Results:", correct)
print("Retriever Accuracy:", round(accuracy, 2), "%")