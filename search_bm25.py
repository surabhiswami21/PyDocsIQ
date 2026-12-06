
import json
import re
from rank_bm25 import BM25Okapi

# Load documentation chunks
with open("processed/embeddings.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Extract text from all chunks
documents = [item["text"] for item in data]

# Tokenize documents
tokenized_documents = [
    re.findall(r"\b\w+\b", doc.lower())
    for doc in documents
]

# Create BM25 index
bm25 = BM25Okapi(tokenized_documents)

# Take user query
query = input("Ask a Python question: ")

# Tokenize query
tokenized_query = re.findall(r"\b\w+\b", query.lower())

# Search relevant documents
scores = bm25.get_scores(tokenized_query)

# Get top 3 document indices
top_indices = sorted(
    range(len(scores)),
    key=lambda i: scores[i],
    reverse=True
)[:3]

# Display results
for rank, idx in enumerate(top_indices, start=1):
    print(f"\nResult {rank}")
    print("Section:", data[idx]["section"])
    print("Source:", data[idx]["source"])
    print("BM25 Score:", scores[idx])
    print("Text:", data[idx]["text"])
    print("-" * 50)
