import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

# Load document chunks
with open("document_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Chunks Loaded:", len(chunks))

print("\nLoading Vector Store...")

# Load saved embeddings
chunk_embeddings = np.load("vector_store.npy")

print("Vector Store Loaded Successfully!")

print("Embedding Shape:", chunk_embeddings.shape)

print("\n==========================================")
print("   Optimized RAG Retriever Ready")
print("==========================================")

while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        print("\nRetriever Closed.")
        break

    # Convert query into embedding
    query_embedding = model.encode([query])

    # Calculate similarity
    scores = cosine_similarity(
        query_embedding,
        chunk_embeddings
    )[0]

    # Retrieve Top 3
    top_indices = np.argsort(scores)[::-1][:3]

    print("\nTop Retrieved Chunks:\n")

    for idx in top_indices:

        print("=" * 80)

        print("Question:")
        print(chunks[idx]["question"])

        print("\nAnswer:")
        print(chunks[idx]["answer"])

        print("\nSimilarity Score:",
              round(scores[idx], 4))

    print("=" * 80)