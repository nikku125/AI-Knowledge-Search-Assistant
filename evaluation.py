import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
with open("preprocessed_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

documents = [item["processed_text"] for item in data]

# TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# Test queries
test_queries = [
    "what is agi",
    "what is react",
    "memory management",
    "workflow automation",
    "agentic ai examples",
    "tree of thoughts",
    "planning",
    "decision making",
    "multi agent systems",
    "what is agentic ai"
]

correct = 0

print("\nEVALUATION RESULTS\n")

for query in test_queries:

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    )[0]

    best_index = scores.argmax()

    print("=" * 80)
    print("Query:", query)

    print("Top Match:")
    print(data[best_index]["question"])

    print("Score:",
          round(scores[best_index], 4))

    if scores[best_index] > 0.30:
        correct += 1

accuracy = (correct / len(test_queries)) * 100

print("\n" + "=" * 80)
print("Queries Tested:", len(test_queries))
print("Relevant Results:", correct)
print("Accuracy:", round(accuracy, 2), "%")