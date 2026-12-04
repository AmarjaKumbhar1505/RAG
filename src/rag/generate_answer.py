
import os
from dotenv import load_dotenv
from groq import Groq

from src.config import LLM_MODEL, PROJECT_ROOT

# 1. Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

# 2. Initialize Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# 3. Define answer generation function
def generate_answer(context, question):

    prompt = f"""
    Answer the user's question using only the context provided below.

    If the answer is not available in the context,
    clearly say that the information is not available.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """

    # 4. Send prompt to Groq
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful utility billing assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=500
    )

    # 5. Extract generated answer
    answer = response.choices[0].message.content

    return answer


# 6. Test the function
if __name__ == "__main__":

    sample_context = """
    Account: CHILD-001
    Location: Pune Plant
    Total Units: 704 kWh
    Peak Charges: Rs. 4,220.00
    Off-Peak Charges: Rs. 1,692.00
    Total Amount: Rs. 7,462.14
    """

    question = "What is the total amount for CHILD-001?"

    answer = generate_answer(
        sample_context,
        question
    )

    print("\n========== GENERATED ANSWER ==========")
    print(answer)
