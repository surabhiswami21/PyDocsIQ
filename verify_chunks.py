
import json
from pathlib import Path

# JSON file location
file_path = Path("processed/chunks.json")

# Load JSON data
with open(file_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total chunks loaded:", len(chunks))

# Display first chunk
print("\nFirst chunk details:")

print("Section:", chunks[0]["section"])
print("Source:", chunks[0]["source"])
print("Text:", chunks[0]["text"][:300])

# Verify metadata
required_keys = {"text", "section", "source"}

for chunk in chunks:
    if not required_keys.issubset(chunk.keys()):
        print("Metadata validation failed!")
        break
else:
    print("\nAll chunks have valid metadata!")
