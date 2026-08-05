from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sentences = [
    "How can AI remember previous interactions?",
    "What is memory management in Agentic AI?"
]

vectorizer = TfidfVectorizer()

vectors = vectorizer.fit_transform(sentences)

score = cosine_similarity(
    vectors[0],
    vectors[1]
)[0][0]

print("Sentence 1:")
print(sentences[0])

print("\nSentence 2:")
print(sentences[1])

print("\nTF-IDF Similarity:",
      round(score, 4))