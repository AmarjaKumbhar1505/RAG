
from src.rag.retrieve_chunks import (
    retrieve_chunks,
    get_documents,
    extract_location,
    calculate_location_consumption,
)

from src.rag.generate_answer import (
    classify_query_intent,
    generate_answer,
)


# =====================================================
# 1. BUILD CONTEXT FOR THE LLM
# =====================================================

def build_context(documents, metadatas):

    context_parts = []

    for i, document in enumerate(documents):

        metadata = metadatas[i] if i < len(metadatas) else {}

        page_number = metadata.get("page_numbers", "Unknown")
        account_id = metadata.get("account_id", "N/A")
        location = metadata.get("location", "N/A")
        section = metadata.get("section", "N/A")

        source = f"""
Source:
Account ID: {account_id}
Location: {location}
Section: {section}
Page Number: {page_number}

Document:
{document}
"""

        context_parts.append(source)

    return "\n\n".join(context_parts)


# =====================================================
# 2. NORMALIZE METADATA
# =====================================================

def get_metadatas(results):

    metadatas = results.get("metadatas", [])

    if metadatas and isinstance(metadatas[0], list):
        metadatas = metadatas[0]

    return metadatas


# =====================================================
# 3. PREPARE LOCATION CONSUMPTION CONTEXT
# =====================================================

def build_location_consumption_context(location, results):

    aggregation = calculate_location_consumption(results)

    if aggregation["account_count"] == 0:
        return None

    account_details = "\n".join(
        f"{account['account_id']}: "
        f"{account['total_units']:,} kWh"
        for account in aggregation["account_details"]
    )

    context = f"""
LOCATION: {location}

CALCULATED AGGREGATE RESULTS:

Number of accounts: {aggregation['account_count']}

Total electricity consumption:
{aggregation['total_consumption']:,} kWh

ACCOUNT-WISE CONSUMPTION:
{account_details}

The total consumption above was calculated using Python.
Use this calculated result. Do not recalculate it.
"""

    return context


# =====================================================
# 4. MAIN APPLICATION
# =====================================================

def main():

    # -------------------------------------------------
    # STEP 1: GET USER QUESTION
    # -------------------------------------------------

    question = input(
        "\nAsk your utility billing question: "
    ).strip()

    if not question:
        print("\nPlease enter a valid question.")
        return

    # -------------------------------------------------
    # STEP 2: CLASSIFY USER QUESTION
    # -------------------------------------------------

    print("\nClassifying user query...")

    classification = classify_query_intent(question)

    # -------------------------------------------------
    # STEP 3: RETRIEVE RELEVANT CHUNKS
    # -------------------------------------------------

    print("\nRetrieving relevant information...")

    results = retrieve_chunks(
        query=question,
        classification=classification
    )

    # -------------------------------------------------
    # STEP 4: EXTRACT DOCUMENTS AND METADATA
    # -------------------------------------------------

    documents = get_documents(results)

    if not documents:
        print("\nNo relevant information found.")
        return

    metadatas = get_metadatas(results)

    # -------------------------------------------------
    # STEP 5: PREPARE CONTEXT BASED ON INTENT
    # -------------------------------------------------

    intent = classification["intent"]

    location = extract_location(question)

    # CASE 1: LOCATION CONSUMPTION QUERY
    if intent == "location_consumption":

        if not location:
            print("\nPlease specify a supported location.")
            return

        print("\nCalculating location consumption...")

        context = build_location_consumption_context(
            location,
            results
        )

        if context is None:
            print("\nNo account consumption data found.")
            return

    # CASE 2: ACCOUNT, BILLING RULES, COMBINED,
    #         OR GENERAL QUERY
    else:

        context = build_context(
            documents,
            metadatas
        )

    # -------------------------------------------------
    # STEP 6: GENERATE FINAL ANSWER
    # -------------------------------------------------

    print("\nGenerating answer...")

    answer = generate_answer(
        context=context,
        question=question
    )

    # -------------------------------------------------
    # STEP 7: DISPLAY FINAL ANSWER
    # -------------------------------------------------

    print("\n========== FINAL RAG ANSWER ==========")
    print(answer)


# =====================================================
# 8. APPLICATION ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
