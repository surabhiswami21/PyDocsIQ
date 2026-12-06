import os
from dotenv import load_dotenv
from google import genai

# 1. Load environment variables from .env
load_dotenv()

# 2. Read Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

# 3. Check whether API key exists
if not api_key:
    raise ValueError("Gemini API key not found. Check your .env file.")

# 4. Create Gemini client
client = genai.Client(api_key=api_key)

# 5. Send a prompt to Gemini
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Explain Python in simple English."
)

# 6. Print Gemini's response
print(response.text)