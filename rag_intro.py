print("=" * 60)
print("Retrieval-Augmented Generation (RAG)")
print("=" * 60)

print("\nWhat is RAG?\n")

print(
    "RAG (Retrieval-Augmented Generation) is an AI architecture "
    "that combines information retrieval with a Large Language Model."
)

print("\nWorkflow:\n")

print("""
User Question
      │
      ▼
Retriever
      │
      ▼
Relevant Documents
      │
      ▼
Large Language Model
      │
      ▼
Generated Answer
""")

print("Why RAG?")

points = [
    "Reduces hallucinations.",
    "Uses external knowledge.",
    "Generates context-aware answers.",
    "Improves factual accuracy.",
    "Supports enterprise knowledge bases."
]

for i, point in enumerate(points, start=1):
    print(f"{i}. {point}")

print("\nWeek 3 Goal:")
print("Build the retrieval pipeline that will later be connected to an LLM.")