import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
with open("preprocessed_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

print("Records Loaded:", len(data))

# Extract processed text
documents = [item["processed_text"] for item in data]

# Create TF-IDF matrix
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

print("AI Knowledge Search Assistant Ready!")

while True:
    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        print("Thank you for using AI Knowledge Search Assistant!")
        break

    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(query_vector, tfidf_matrix)
    scores = similarities[0]

    top_indices = scores.argsort()[::-1]

    count = 0

    print("\nTop Results:\n")

    for idx in top_indices:

        if scores[idx] > 0:

            print("=" * 80)
            print("Question:")
            print(data[idx]["question"])

            print("\nAnswer:")
            print(data[idx]["answer"])

            print("\nSimilarity Score:",
                  round(scores[idx], 4))

            print("=" * 80)

            count += 1

        if count == 3:
            break

    if count == 0:
        print("No relevant results found.")