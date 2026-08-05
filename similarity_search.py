import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
with open("preprocessed_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

print("Records Loaded:", len(data))

# Extract processed text
documents = [item["processed_text"] for item in data]

# TF-IDF
vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)

# User Query
query = input("\nEnter your query: ")

# Convert query into vector
query_vector = vectorizer.transform([query])

# Calculate similarity
similarities = cosine_similarity(query_vector, tfidf_matrix)

scores = similarities[0]

print("\nTop 5 Similarity Scores:")

top_indices = scores.argsort()[::-1]

count = 0

for idx in top_indices:
    if scores[idx] > 0:
        print("\nQuestion:", data[idx]["question"])
        print("Score:", round(scores[idx], 4))
        print("-" * 50)

        count += 1

    if count == 5:
        break