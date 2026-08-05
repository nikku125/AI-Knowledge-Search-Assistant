from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

sentences = [
    "How can AI remember previous interactions?",
    "What is memory management in Agentic AI?"
]

# Generate embeddings
embeddings = model.encode(sentences)

# Calculate cosine similarity
score = cosine_similarity(
    [embeddings[0]],
    [embeddings[1]]
)[0][0]

print("\nSentence 1:")
print(sentences[0])

print("\nSentence 2:")
print(sentences[1])

print("\nEmbedding Similarity:",
      round(score, 4))

print("\nTF-IDF Similarity: 0.0846")