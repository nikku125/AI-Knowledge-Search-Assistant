import json

# Load dataset
with open("combined_chatbot_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

print("Original Records:", len(data))

cleaned_data = []
seen = set()

for item in data:

    # Create unique identifier
    key = (
        item["question"].strip().lower(),
        item["answer"].strip().lower()
    )

    # Skip duplicates
    if key not in seen:
        seen.add(key)
        cleaned_data.append(item)

print("Records After Removing Duplicates:", len(cleaned_data))

# Reassign IDs
for i, item in enumerate(cleaned_data, start=1):
    item["id"] = i

# Save cleaned dataset
with open("cleaned_dataset.json", "w", encoding="utf-8") as file:
    json.dump(cleaned_data, file, indent=4)

print("Cleaned dataset saved as cleaned_dataset.json")