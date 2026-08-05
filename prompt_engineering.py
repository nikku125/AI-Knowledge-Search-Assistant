print("=" * 60)
print("Prompt Engineering for RAG")
print("=" * 60)

query = "What is AGI?"

retrieved_chunks = [
    {
        "question": "Is Agentic AI the same as AGI?",
        "answer": "No. AGI refers to Artificial General Intelligence capable of human-level intelligence across all domains, while Agentic AI focuses on autonomous task execution."
    },
    {
        "question": "What is Agentic AI?",
        "answer": "Agentic AI can plan and execute multi-step tasks autonomously using tools and reasoning."
    },
    {
        "question": "How do AI agents work?",
        "answer": "AI agents observe their environment, make decisions, and perform actions to achieve goals."
    }
]

context = ""

for chunk in retrieved_chunks:
    context += f"Question: {chunk['question']}\n"
    context += f"Answer: {chunk['answer']}\n\n"

prompt = f"""
You are an AI Knowledge Search Assistant.

Answer the user's question only using the context below.

Context:
{context}

User Question:
{query}

Answer:
"""

print("\nGenerated Prompt:\n")
print(prompt)