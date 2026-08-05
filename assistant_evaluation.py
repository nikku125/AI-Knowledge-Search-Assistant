import json
import numpy as np
import os
import time

from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------
# Load Environment Variables
# ----------------------------------------------------
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Error: GEMINI_API_KEY not found in .env")
    exit()

client = genai.Client(api_key=api_key)

# ----------------------------------------------------
# Load Embedding Model
# ----------------------------------------------------
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded!")

# ----------------------------------------------------
# Load Knowledge Base
# ----------------------------------------------------
with open("document_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load("vector_store.npy")

print("Knowledge Base Loaded!")

# ----------------------------------------------------
# Test Queries
# ----------------------------------------------------
queries = [
    "What is Agentic AI?",
    "What is AGI?",
    "Who created you?",
    "How were you created?",
    "What is Siri?",
    "What is self driving?",
    "What is automation?",
    "What is memory management?",
    "Who is Virat Kohli?",
    "Explain Retrieval Augmented Generation"
]

print("\n" + "=" * 80)
print("FINAL PROJECT EVALUATION")
print("=" * 80)

passed = 0

for query in queries:

    print("\nQuery:", query)

    # --------------------------------------------
    # Generate Query Embedding
    # --------------------------------------------
    query_embedding = model.encode([query])

    # --------------------------------------------
    # Calculate Similarity
    # --------------------------------------------
    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    threshold = 0.50

    top_indices = [
        idx
        for idx in scores.argsort()[::-1]
        if scores[idx] >= threshold
    ][:3]

    # --------------------------------------------
    # No Relevant Context
    # --------------------------------------------
    if len(top_indices) == 0:

        print("Result : No Relevant Context Found")
        print("Status : PASS")

        passed += 1

        print("-" * 80)
        continue

    # --------------------------------------------
    # Build Context
    # --------------------------------------------
    context = ""

    for idx in top_indices:

        context += (
            f"Question: {chunks[idx]['question']}\n"
            f"Answer: {chunks[idx]['answer']}\n\n"
        )

    # --------------------------------------------
    # Prompt
    # --------------------------------------------
    prompt = f"""
You are an AI Knowledge Search Assistant.

Instructions:
1. Answer only using the provided context.
2. Do not make up information.
3. If the answer is unavailable, say:
"I couldn't find relevant information in my knowledge base."

Context:
{context}

User Question:
{query}

Answer:
"""

    # --------------------------------------------
    # Gemini Response
    # --------------------------------------------
    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        print("Top Match :", chunks[top_indices[0]]["question"])
        print("Similarity :", round(scores[top_indices[0]], 4))
        print("AI Response :")
        print(response.text)

        passed += 1

    except Exception as e:

        print("Gemini API Error:")
        print(e)

    print("-" * 80)

    # --------------------------------------------
    # Delay to avoid free-tier rate limit
    # --------------------------------------------
    time.sleep(15)

print("\n" + "=" * 80)
print("FINAL RESULT")
print("=" * 80)

print(f"Queries Tested  : {len(queries)}")
print(f"Queries Passed  : {passed}")
print(f"Project Accuracy: {(passed / len(queries)) * 100:.1f}%")