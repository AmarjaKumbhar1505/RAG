import os
import json
from dotenv import load_dotenv
from groq import Groq

from src.config import LLM_MODEL, PROJECT_ROOT


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES AND INITIALIZE GROQ
# --------------------------------------------------

load_dotenv(PROJECT_ROOT / ".env")

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# --------------------------------------------------
# 2. INTENT CLASSIFICATION PROMPT
# --------------------------------------------------

INTENT_CLASSIFICATION_PROMPT = """
You are an intent classifier for a utility billing RAG application.

Analyze the user's question and classify it into exactly one of
the following intents:

1. account_details
   The user wants information about a specific child account.
   Example: "Show CHILD-001 details"

2. location_consumption
   The user wants consumption information or aggregate consumption
   for all accounts belonging to a particular location.
   Example: "Show Pune Plant consumption"

3. billing_rules
   The user wants explanations of tariff rules, peak/off-peak rates,
   billing rules, or charge definitions.
   Example: "Explain peak and off-peak electricity charges"
   Example: "Explain billing rules for Pune Plant"

4. bill_calculation
   The user explicitly wants a bill or charge calculation.
   Example: "Calculate the total bill for CHILD-001"

5. combined_query
   The user needs information from multiple data sources to answer
   the question, such as location account data together with tariff
   rules and charge definitions.
   Example: "Explain how Pune Plant consumption is billed"

6. general
   The question is unrelated to the specific utility bill dataset
   or does not require retrieving its records.

IMPORTANT ROUTING RULES:

- needs_account_data is true when a specific child account's
  information is required.
- needs_location_data is true when actual account records for a
  location are required.
- Merely mentioning a location does NOT mean location account
  records are required.
- For billing_rules, both needs_tariff and
  needs_charge_definitions must be true.
- For bill_calculation, tariff rules and charge definitions
  are required, and needs_calculation must be true.
- For "Show Pune Plant consumption", needs_location_data must
  be true, but needs_tariff and needs_charge_definitions can
  remain false.
- For "Explain billing rules for Pune Plant", retrieve tariff
  rules and charge definitions only. Do not retrieve all Pune
  Plant account records.
- For "Explain how Pune Plant consumption is billed", retrieve
  location account data, tariff rules, and charge definitions.
- Do not set needs_calculation to true unless the user actually
  asks for a calculation.

Return ONLY valid JSON. Do not include Markdown or explanations.

Use exactly this JSON structure:

{
    "intent": "one of the six intents",
    "needs_account_data": true,
    "needs_location_data": false,
    "needs_tariff": true,
    "needs_charge_definitions": true,
    "needs_calculation": false
}
"""


# --------------------------------------------------
# 3. CLASSIFY USER QUERY
# --------------------------------------------------

def classify_query_intent(query):

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": INTENT_CLASSIFICATION_PROMPT
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            temperature=0,
            max_completion_tokens=300
        )

        result = response.choices[0].message.content.strip()

        # Handle a possible Markdown JSON response.
        if result.startswith("```"):
            result = result.replace("```json", "")
            result = result.replace("```", "")
            result = result.strip()

        classification = json.loads(result)

        allowed_intents = {
            "account_details",
            "location_consumption",
            "billing_rules",
            "bill_calculation",
            "combined_query",
            "general"
        }

        if classification.get("intent") not in allowed_intents:
            raise ValueError("Invalid intent returned by the model.")

        boolean_fields = [
            "needs_account_data",
            "needs_location_data",
            "needs_tariff",
            "needs_charge_definitions",
            "needs_calculation"
        ]

        for field in boolean_fields:
            if not isinstance(classification.get(field), bool):
                raise ValueError(
                    f"Invalid or missing boolean field: {field}"
                )

        # --------------------------------------------------
        # 4. DETERMINISTIC ROUTING RULES
        # --------------------------------------------------

        intent = classification["intent"]

        # A specific account query always needs account data.
        if intent == "account_details":
            classification["needs_account_data"] = True

        # A location consumption query always needs location data.
        if intent == "location_consumption":
            classification["needs_location_data"] = True

        # Billing-rule questions always need both rule sections.
        if intent == "billing_rules":
            classification["needs_tariff"] = True
            classification["needs_charge_definitions"] = True

        # Bill calculations require billing rules and calculation.
        if intent == "bill_calculation":
            classification["needs_tariff"] = True
            classification["needs_charge_definitions"] = True
            classification["needs_calculation"] = True

        # Print final routing decision.
        print("\n========== QUERY CLASSIFICATION ==========")
        print(json.dumps(classification, indent=4))

        return classification

    except Exception as error:

        print("\nIntent classification failed:", error)
        print("Using safe fallback classification.")

        return {
            "intent": "general",
            "needs_account_data": False,
            "needs_location_data": False,
            "needs_tariff": False,
            "needs_charge_definitions": False,
            "needs_calculation": False
        }


# --------------------------------------------------
# 5. GENERATE ANSWER USING GROQ
# --------------------------------------------------

def generate_answer(context, question):

    prompt = f"""
    Answer the user's question using only the context provided below.

    Follow these rules:
    1. Use only the information available in the context.
    2. Do not invent account values, rates, or billing rules.
    3. If the answer is not available in the context,
       clearly say that the information is not available.
    4. If a calculation result is provided in the context,
       use that result instead of recalculating it.
    5. Present the answer clearly and directly.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """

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
        max_completion_tokens=1200
    )

    print("\nFinish reason:", response.choices[0].finish_reason)
    print("Completion tokens:", response.usage.completion_tokens)

    answer = response.choices[0].message.content

    return answer.strip()


# --------------------------------------------------
# 6. TEST INTENT CLASSIFICATION AND ANSWER GENERATION
# --------------------------------------------------

if __name__ == "__main__":

    test_queries = [
        "Show CHILD-001 details",
        "Show Pune Plant consumption",
        "Explain peak and off-peak electricity charges",
        "Calculate the total bill for CHILD-001",
        "Explain billing rules for Pune Plant",
        "Explain how Pune Plant consumption is billed",
        "What is electricity billing?"
    ]

    print("\n========== TESTING INTENT CLASSIFICATION ==========")

    for query in test_queries:

        print("\nUser Query:", query)

        classification = classify_query_intent(query)

        print("Predicted Intent:", classification["intent"])

    # Test answer generation separately.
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
        context=sample_context,
        question=question
    )

    print("\n========== GENERATED ANSWER ==========")
    print(answer)
