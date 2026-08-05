from dotenv import load_dotenv
from google import genai
import os

# Load environment variables
load_dotenv()

# Read API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Error: GEMINI_API_KEY not found in .env")
    exit()

# Create Gemini client
client = genai.Client(api_key=api_key)

print("✅ Gemini Connected Successfully!\n")

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain Retrieval-Augmented Generation (RAG) in simple words."
)

print("Gemini Response:\n")
print(response.text)