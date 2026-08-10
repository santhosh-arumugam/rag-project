import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

text_to_embed = "My first sentence for embedding to store in vector database"
print(f"Original text: {text_to_embed}")

print("Sending text to Gemini for embedding...")

result = client.models.embed_content(
    model = "gemini-embedding-001",
    contents = text_to_embed
)

vector = result.embeddings[0].values

print(f"Length of vector: {len(vector)}")
# print(vector)