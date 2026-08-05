# AI Knowledge Search Assistant

An AI-powered Knowledge Search Assistant that uses Semantic Search and Retrieval-Augmented Generation (RAG) to retrieve relevant information from a custom knowledge base and generate accurate responses using Google Gemini.

---

## Features

- Keyword Search using TF-IDF
- Semantic Search using Sentence Transformers
- Document Chunking
- Vector Store
- Retrieval-Augmented Generation (RAG)
- Google Gemini LLM Integration

---

## Project Structure

AI-Knowledge-Search-Assistant/
│
├── ai_knowledge_assistant.py
├── assistant_evaluation.py
├── document_chunking.py
├── retriever.py
├── vector_store.py
├── semantic_search_engine.py
├── requirements.txt
├── .env.example
├── README.md

---

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Knowledge-Search-Assistant.git

cd AI-Knowledge-Search-Assistant
```

---

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Install SpaCy English Model

```bash
python -m spacy download en_core_web_sm
```

---

### 4. Create Environment File

Rename:

```
.env.example
```

to

```
.env
```

and replace

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE
```

with your own Gemini API key.

---

## Running the Project

### Run the AI Knowledge Assistant

```bash
python ai_knowledge_assistant.py
```

---

### Run Project Evaluation

```bash
python assistant_evaluation.py
```

---

## Required Files

The following files must exist before running:

- cleaned_dataset.json
- preprocessed_dataset.json
- document_chunks.json
- vector_store.npy

---

## Technologies Used

- Python
- Sentence Transformers
- Google Gemini API
- Scikit-learn
- SpaCy
- NumPy
- PyTorch

---

## Notes

- The project uses Google Gemini API.
- A valid Gemini API key is required.
- The free Gemini API may have daily request limits.
