from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

documents = [
    "What is memory management in Agentic AI?",
    "How do self-driving cars improve highway driving?",
    "What is the ReAct framework in Agentic AI?",
    "What is Artificial General Intelligence?"
]

query = input("\nEnter your query: ")

# Generate embeddings
doc_embeddings = model.encode(documents)

query_embedding = model.encode([query])

# Calculate similarity
scores = cosine_similarity(
    query_embedding,
    doc_embeddings
)[0]

# Find best match
best_index = scores.argmax()

print("\nMost Similar Result:")
print(documents[best_index])

print("\nSimilarity Score:",
      round(scores[best_index], 4))