import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
with open("cleaned_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

questions = [item["question"] for item in data]

print("Records Loaded:", len(data))

# TF-IDF
print("\nBuilding TF-IDF matrix...")
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(questions)

# Semantic Model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")
embeddings = model.encode(
    questions,
    show_progress_bar=True
)

test_queries = [
    "what is self driving",
    "How can AI remember previous interactions?",
    "Explain AGI",
    "Tell me about autonomous vehicles",
    "How do agents plan tasks?"
]

print("\nCOMPARISON RESULTS\n")

for query in test_queries:

    print("=" * 80)
    print("Query:", query)

    # TF-IDF
    tfidf_query = tfidf.transform([query])

    tfidf_scores = cosine_similarity(
        tfidf_query,
        tfidf_matrix
    )[0]

    tfidf_best = tfidf_scores.argmax()

    # Semantic
    query_embedding = model.encode([query])

    semantic_scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    semantic_best = semantic_scores.argmax()

    print("\nTF-IDF Top Result:")
    print(questions[tfidf_best])

    print("Score:",
          round(tfidf_scores[tfidf_best], 4))

    print("\nSemantic Top Result:")
    print(questions[semantic_best])

    print("Score:",
          round(semantic_scores[semantic_best], 4))