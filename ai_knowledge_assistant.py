import json
import numpy as np
import os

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

# ----------------------------------------------------
# Initialize Gemini Client
# ----------------------------------------------------
client = genai.Client(api_key=api_key)

# ----------------------------------------------------
# Load Sentence Transformer Model
# ----------------------------------------------------
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")

# ----------------------------------------------------
# Load Document Chunks
# ----------------------------------------------------
with open("document_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print(f"Document Chunks Loaded: {len(chunks)}")

# ----------------------------------------------------
# Load Vector Store
# ----------------------------------------------------
embeddings = np.load("vector_store.npy")

print("Vector Store Loaded!")

print("\n====================================================")
print("      AI Knowledge Search Assistant Ready")
print("====================================================")

# ----------------------------------------------------
# Chat Loop
# ----------------------------------------------------
while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        print("\nThank you for using AI Knowledge Search Assistant.")
        break

    # --------------------------------------------
    # Generate Query Embedding
    # --------------------------------------------
    query_embedding = model.encode([query])

    # --------------------------------------------
    # Calculate Cosine Similarity
    # --------------------------------------------
    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    # --------------------------------------------
    # Retrieve Top Relevant Chunks
    # --------------------------------------------
    threshold = 0.50

    top_indices = [
        idx
        for idx in scores.argsort()[::-1]
        if scores[idx] >= threshold
    ][:3]

    if len(top_indices) == 0:
        print("\nNo relevant information found in the knowledge base.\n")
        continue

    context = ""

    print("\nRetrieved Context:\n")

    for idx in top_indices:

        chunk = chunks[idx]

        print(f"Question   : {chunk['question']}")
        print(f"Similarity : {scores[idx]:.4f}")
        print("-" * 60)

        context += (
            f"Question: {chunk['question']}\n"
            f"Answer: {chunk['answer']}\n\n"
        )

    # --------------------------------------------
    # Prompt
    # --------------------------------------------
    prompt = f"""
You are an AI Knowledge Search Assistant.

Instructions:
- Answer ONLY using the provided context.
- Do NOT make up information.
- Keep the answer clear and concise.
- If the answer is not found in the context, reply:
  "I couldn't find relevant information in my knowledge base."

Context:
{context}

User Question:
{query}

Answer:
"""

    print("\nGenerating AI Response...\n")

    # --------------------------------------------
    # Gemini Response
    # --------------------------------------------
    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        print("=" * 80)
        print("AI Response:\n")
        print(response.text)
        print("=" * 80)

    except Exception as e:

        print("\nError while generating response:")
        print(e)