import json
import spacy

print("Loading SpaCy model...")
nlp = spacy.load("en_core_web_sm")

# Load cleaned dataset
with open("cleaned_dataset.json", "r", encoding="utf-8") as file:
    data = json.load(file)

print("Records Loaded:", len(data))

for item in data:
    text = item["question"] + " " + item["answer"]

    doc = nlp(text.lower())

    tokens = []

    for token in doc:
        if (
            not token.is_stop
            and not token.is_punct
            and not token.is_space
            and not token.like_num
        ):
            tokens.append(token.lemma_)

    item["processed_text"] = " ".join(tokens)

# Save processed dataset
with open("preprocessed_dataset.json", "w", encoding="utf-8") as file:
    json.dump(data, file, indent=4)

print("Preprocessing completed successfully!")
print("Saved as preprocessed_dataset.json")

print("\nSample:")
print(data[0]["question"])
print(data[0]["processed_text"][:150])