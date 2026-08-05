from sentence_transformers import SentenceTransformer

print("Loading model...")

# Load pre-trained model
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

sentences = [
    "How can AI remember previous interactions?",
    "What is memory management in Agentic AI?"
]

# Generate embeddings
embeddings = model.encode(sentences)

print("\nEmbeddings Generated!")

print("\nSentence 1:")
print(sentences[0])

print("\nEmbedding Shape:")
print(embeddings[0].shape)

print("\nFirst 10 Values:")
print(embeddings[0][:10])