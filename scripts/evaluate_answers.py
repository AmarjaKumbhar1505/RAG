
import json

from src.config import PROCESSED_DIR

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


# ============================================================
# LOAD EVALUATION DATASET
# ============================================================

EVALUATION_DATASET_PATH = (
    PROCESSED_DIR / "evaluation_dataset.json"
)

with open(EVALUATION_DATASET_PATH, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

questions = evaluation_data["questions"]

print("Answer evaluation dataset loaded successfully!")
print("Total evaluation questions:", len(questions))


# ============================================================
# EXTRACT RETRIEVED METADATA
# ============================================================

def get_metadatas(results):

    metadatas = results.get("metadatas", [])

    if metadatas and isinstance(metadatas[0], list):
        metadatas = metadatas[0]

    return metadatas


# ============================================================
# BUILD RETRIEVED CONTEXT
# ============================================================

def build_context(documents, metadatas):

    context_parts = []

    for i, document in enumerate(documents):

        metadata = (
            metadatas[i] if i < len(metadatas) else {}
        )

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


def build_location_consumption_context(location, results):

    aggregation = calculate_location_consumption(results)

    if aggregation["account_count"] == 0:
        return None

    account_details = "\n".join(
        f"{account['account_id']}: {account['total_units']:,} kWh"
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



def generate_answer_for_question(question_data):

    question = question_data["question"]

    print("\n" + "=" * 60)
    print("Question ID:", question_data["id"])
    print("Question:", question)

    # Step 1: Classify the question
    classification = classify_query_intent(question)

    print("Detected intent:", classification["intent"])

    # Step 2: Retrieve relevant chunks
    results = retrieve_chunks(
        query=question,
        classification=classification
    )

    # Step 3: Extract documents and metadata
    documents = get_documents(results)
    metadatas = get_metadatas(results)

    if not documents:
        print("No relevant context retrieved.")
        return None

    # Step 4: Build context
    intent = classification["intent"]
    location = extract_location(question)

    if intent == "location_consumption":

        if not location:
            print("No supported location detected.")
            return None

        context = build_location_consumption_context(
            location,
            results
        )

    else:
        context = build_context(documents, metadatas)

    if not context:
        print("Unable to build context.")
        return None

    # Step 5: Generate the answer
    answer = generate_answer(
        context=context,
        question=question
    )

    print("\nGenerated answer:")
    print(answer)

    return {
        "id": question_data["id"],
        "category": question_data["category"],
        "question": question,
        "expected_answer": question_data["expected_answer"],
        "generated_answer": answer,
        "retrieved_chunk_ids": (
            results.get("ids", [[]])[0]
            if results.get("ids")
            else []
        ),
        "relevant_chunk_ids": question_data["relevant_chunk_ids"]
    }


print("\nAnswer evaluation setup completed!")



# ============================================================
# RUN ANSWER GENERATION FOR ALL QUESTIONS
# ============================================================

all_results = []

for question_data in questions:

    result = generate_answer_for_question(question_data)

    if result:
        all_results.append(result)


# ============================================================
# SAVE GENERATED ANSWERS
# ============================================================

OUTPUT_PATH = PROCESSED_DIR / "answer_evaluation_results.json"

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    json.dump(
        all_results,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\n" + "=" * 60)
print("ANSWER GENERATION EVALUATION COMPLETED")
print("Total questions:", len(questions))
print("Successfully generated:", len(all_results))
print("Saved results to:", OUTPUT_PATH)


