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
   The user wants consumption information, account lists, or
   aggregate consumption for accounts belonging to a location.
   Example: "Show Pune Plant consumption"
   Example: "Which child accounts belong to Pune Plant?"

3. billing_rules
   The user wants explanations of tariff rules, peak/off-peak rates,
   billing rules, or charge definitions.
   Example: "Explain peak and off-peak electricity charges"

4. bill_calculation
   The user explicitly wants a bill or charge calculation.
   Example: "Calculate the total bill for CHILD-001"

5. combined_query
   The user needs information from multiple data sources, such as
   location account data together with tariff rules and definitions.
   Example: "Explain how Pune Plant consumption is billed"

6. parent_summary
   The user wants consolidated billing summary information for
   the parent account, including total consumption, total amount,
   or number of child accounts.
   Example: "What is the total consolidated electricity consumption?"
   Example: "What is the consolidated amount for the parent account?"

7. reconciliation
   The user asks about reconciliation, validation rules, consistency
   checks, or whether tariff values are illustrative or official.
   Example: "What validation rule connects total units, peak units,
   and off-peak units?"
   Example: "Are these official electricity tariffs?"

8. general
   The question is unrelated to the specific utility bill dataset
   or does not require retrieving its records.

IMPORTANT ROUTING RULES:

- needs_account_data is true when a specific child account's
  information is required.
- needs_location_data is true when actual account records for
  a location are required.
- needs_parent_summary is true when consolidated parent-level
  billing summary information is required.
- needs_tariff is true when tariff rules are required.
- needs_charge_definitions is true when charge definitions
  are required.
- needs_reconciliation is true when reconciliation notes are required.

- Merely mentioning a location does NOT mean location account
  records are required.
- For billing_rules, needs_tariff and
  needs_charge_definitions must both be true.
- For bill_calculation, tariff rules and charge definitions
  are required, and needs_calculation must be true.
- For parent_summary, needs_parent_summary must be true.
- For reconciliation, needs_reconciliation must be true.
- For "Which child accounts belong to Pune Plant",
  needs_location_data must be true.
- For "Explain billing rules for Pune Plant", retrieve tariff
  rules and charge definitions only.
- For "Explain how Pune Plant consumption is billed", retrieve
  location account data, tariff rules, and charge definitions.
- For general questions, all retrieval flags must be false.
- Do not set needs_calculation to true unless the user actually
  asks for a calculation.

Return ONLY valid JSON. Do not include Markdown or explanations.

Use exactly this JSON structure:

{
    "intent": "one of the eight intents",
    "needs_account_data": false,
    "needs_location_data": false,
    "needs_parent_summary": false,
    "needs_tariff": false,
    "needs_charge_definitions": false,
    "needs_reconciliation": false,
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
            "parent_summary",
            "reconciliation",
            "general"
        }

        if classification.get("intent") not in allowed_intents:
            raise ValueError("Invalid intent returned by the model.")

        boolean_fields = [
            "needs_account_data",
            "needs_location_data",
            "needs_parent_summary",
            "needs_tariff",
            "needs_charge_definitions",
            "needs_reconciliation",
            "needs_calculation"
        ]

        for field in boolean_fields:
            if not isinstance(classification.get(field), bool):
                raise ValueError(
                    f"Invalid or missing boolean field: {field}"
                )

        # Deterministic routing rules

        intent = classification["intent"]

        if intent == "account_details":
            classification["needs_account_data"] = True

        if intent == "location_consumption":
            classification["needs_location_data"] = True

        if intent == "billing_rules":
            classification["needs_tariff"] = True
            classification["needs_charge_definitions"] = True

        if intent == "bill_calculation":
            classification["needs_tariff"] = True
            classification["needs_charge_definitions"] = True
            classification["needs_calculation"] = True

        if intent == "parent_summary":
            classification["needs_parent_summary"] = True

        if intent == "reconciliation":
            classification["needs_reconciliation"] = True

        if intent == "combined_query":
            classification["needs_location_data"] = True
            classification["needs_tariff"] = True
            classification["needs_charge_definitions"] = True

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
            "needs_parent_summary": False,
            "needs_tariff": False,
            "needs_charge_definitions": False,
            "needs_reconciliation": False,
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
