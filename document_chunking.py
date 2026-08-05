import json

print("Loading dataset...")

# Load cleaned dataset
with open("cleaned_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

print("Records Loaded:", len(data))

print("\nCreating document chunks...")

chunks = []

# Create chunks
for item in data:

    chunk = {
        "id": item["id"],
        "topic": item["topic"],
        "question": item["question"],
        "answer": item["answer"]
    }

    chunks.append(chunk)

print("Chunks Created Successfully!")

print("Total Chunks:", len(chunks))

# Save chunks into a new JSON file
with open("document_chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4)

print("Chunks saved as document_chunks.json")

# Display first chunk
print("\nSample Chunk:\n")
print(chunks[0])