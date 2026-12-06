
import json
import faiss
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from google import genai
import os

# Load API key
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Load documentation chunks
with open("processed/embeddings.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Load FAISS index
index = faiss.read_index("processed/faiss.index")

# User question
query = input("Ask a Python question: ")

# Generate query embedding
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query,
    config={"task_type": "RETRIEVAL_QUERY"}
)

query_vector = np.array(
    [result.embeddings[0].values],
    dtype="float32"
)

# Search top 3 relevant chunks
distances, indices = index.search(query_vector, 3)

print("\nRelevant documentation:\n")

for rank, idx in enumerate(indices[0]):
    if idx == -1:
        continue

    print(f"Result {rank + 1}")
    print("Section:", data[idx]["section"])
    print("Source:", data[idx]["source"])
    print("Distance:", distances[0][rank])
    print("Text:", data[idx]["text"])
    print("-" * 50)
