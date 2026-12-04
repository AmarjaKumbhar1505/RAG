
import os
import sys
from dotenv import load_dotenv
from groq import Groq

from src.config import LLM_MODEL, PROJECT_ROOT

# Print non-ASCII characters (e.g. fancy dashes) safely on Windows consoles
sys.stdout.reconfigure(encoding="utf-8")

# 1. Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

# 2. Initialize Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# 3. Send a prompt to the LLM
response = client.chat.completions.create(
    model=LLM_MODEL,
    messages=[
        {
            "role": "system",
            "content": "You are a helpful AI assistant."
        },
        {
            "role": "user",
            "content": "Explain RAG in simple terms with a real-world example."
        }
    ],
    temperature=0.2,
    max_completion_tokens=300
)

# 4. Extract the generated answer
answer = response.choices[0].message.content

print("\n========== GROQ RESPONSE ==========")
print(answer)

# 5. Display token usage
print("\n========== TOKEN USAGE ==========")
print("Prompt tokens:", response.usage.prompt_tokens)
print("Completion tokens:", response.usage.completion_tokens)
print("Total tokens:", response.usage.total_tokens)
