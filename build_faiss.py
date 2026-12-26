
import json
import faiss
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PYTHON_VERSION = "3.14.0"

processed_dir = BASE_DIR / "processed"
input_file = processed_dir / f"embeddings-{PYTHON_VERSION}.json"

with open(input_file, "r", encoding="utf-8") as file:
    data = json.load(file)

vectors = np.array(
    [item["embedding"] for item in data],
    dtype="float32"
)

dimension = vectors.shape[1]

# Create FAISS index
index = faiss.IndexFlatL2(dimension)

index.add(vectors)

# Save version-specific index
processed_dir.mkdir(parents=True, exist_ok=True)
output_file = processed_dir / f"faiss-{PYTHON_VERSION}.index"

faiss.write_index(index, str(output_file))

print("FAISS index created successfully!")
print("Python version:", PYTHON_VERSION)
print("Total vectors:", index.ntotal)
print("Vector dimensions:", dimension)
print("Saved at:", output_file)
