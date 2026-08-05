import json
import numpy as np
from sentence_transformers import SentenceTransformer

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

# Load chunks
with open("document_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Chunks Loaded:", len(chunks))

questions = [chunk["question"] for chunk in chunks]

print("\nGenerating embeddings...")

embeddings = model.encode(
    questions,
    show_progress_bar=True
)

print("Embeddings Generated Successfully!")

# Save embeddings
np.save("vector_store.npy", embeddings)

print("\nVector Store saved as vector_store.npy")

print("\nVector Shape:")

print(embeddings.shape)