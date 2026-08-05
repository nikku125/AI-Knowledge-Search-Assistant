import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading embedding model...")

# Load Sentence Transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

# Load document chunks
with open("document_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Chunks Loaded:", len(chunks))

# Extract questions from chunks
questions = [chunk["question"] for chunk in chunks]

print("\nGenerating embeddings for document chunks...")

# Generate embeddings for all questions
chunk_embeddings = model.encode(
    questions,
    show_progress_bar=True
)

print("Embeddings Generated Successfully!")

print("\n==========================================")
print("      RAG Retriever Ready")
print("==========================================")

while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        print("\nExiting Retriever...")
        break

    # Convert user query into embedding
    query_embedding = model.encode([query])

    # Calculate cosine similarity
    scores = cosine_similarity(
        query_embedding,
        chunk_embeddings
    )[0]

    # Retrieve Top 3 most relevant chunks
    top_indices = np.argsort(scores)[::-1][:3]

    print("\nTop Retrieved Chunks:\n")

    for index in top_indices:

        print("=" * 80)

        print("Question:")
        print(chunks[index]["question"])

        print("\nAnswer:")
        print(chunks[index]["answer"])

        print("\nSimilarity Score:",
              round(scores[index], 4))

    print("=" * 80)