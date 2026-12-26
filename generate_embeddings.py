
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
PYTHON_VERSION = "3.14.0"

load_dotenv(BASE_DIR / ".env", override=False)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

# Load version-specific chunks
output_dir = BASE_DIR / "processed"
input_file = output_dir / f"chunks-{PYTHON_VERSION}.json"

with open(input_file, "r", encoding="utf-8") as file:
    chunks = json.load(file)

if not chunks:
    raise ValueError(f"No chunks found in {input_file}")

print("Total chunks loaded:", len(chunks))

texts = [chunk["text"] for chunk in chunks]

# Generate embeddings
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=texts,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_DOCUMENT"
    )
)

# Preserve metadata with embeddings
embedded_chunks = []

for chunk, embedding in zip(chunks, result.embeddings):

    embedded_chunks.append({
        "text": chunk["text"],
        "section": chunk["section"],
        "source": chunk["source"],
        "version": chunk["version"],
        "embedding": embedding.values
    })

# Save embeddings
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / f"embeddings-{PYTHON_VERSION}.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(embedded_chunks, file, indent=4)

print("\nEmbeddings generated successfully!")
print("Total embeddings:", len(embedded_chunks))
print("Vector dimensions:", len(embedded_chunks[0]["embedding"]))
print("Python version:", PYTHON_VERSION)
print("Saved at:", output_file)
