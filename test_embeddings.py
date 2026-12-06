import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

result = client.models.embed_content(
    model="gemini-embedding-001",
    contents="Python lists can store multiple values."
)

print("Embedding generated successfully!")
print("Vector dimensions:", len(result.embeddings[0].values))