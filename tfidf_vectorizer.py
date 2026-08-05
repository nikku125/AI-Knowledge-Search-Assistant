import json
from sklearn.feature_extraction.text import TfidfVectorizer

# Load preprocessed dataset
with open("preprocessed_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

print("Records Loaded:", len(data))

# Extract processed text
documents = [item["processed_text"] for item in data]

print("Creating TF-IDF matrix...")

# Create vectorizer
vectorizer = TfidfVectorizer()

# Convert documents into vectors
tfidf_matrix = vectorizer.fit_transform(documents)

print("TF-IDF Matrix Created Successfully!")

# Matrix dimensions
print("Matrix Shape:", tfidf_matrix.shape)

# Vocabulary size
print("Vocabulary Size:", len(vectorizer.vocabulary_))

# Display first 20 vocabulary words
print("\nFirst 20 Vocabulary Words:")

words = list(vectorizer.vocabulary_.keys())

for word in words[:20]:
    print(word)