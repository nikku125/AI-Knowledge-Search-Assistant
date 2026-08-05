import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

# Load dataset
with open("cleaned_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

print("Records Loaded:", len(data))

# Use questions for embeddings
questions = [item["question"] for item in data]

print("Generating embeddings...")

question_embeddings = model.encode(
    questions,
    show_progress_bar=True
)

print("Embeddings Generated!")

print("\nSemantic Search Assistant Ready!")

while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode([query])

    scores = cosine_similarity(
        query_embedding,
        question_embeddings
    )[0]

    top_indices = np.argsort(scores)[::-1][:3]

    print("\nTop Results:\n")

    for idx in top_indices:

        print("=" * 80)

        print("Question:")
        print(data[idx]["question"])

        print("\nAnswer:")
        print(data[idx]["answer"])

        print("\nSimilarity Score:",
              round(scores[idx], 4))

    print("=" * 80)