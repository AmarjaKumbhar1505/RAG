import json

from src.rag.retrieve_chunks import model, collection
from src.rag.retrieve_chunks import retrieve_chunks
from src.rag.generate_answer import classify_query_intent
from src.rag.retrieve_chunks import retrieve_chunks
from src.rag.generate_answer import classify_query_intent

from src.config import PROCESSED_DIR

EVALUATION_DATASET_PATH = (
    PROCESSED_DIR / "evaluation_dataset.json"
)


with open(EVALUATION_DATASET_PATH, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)


questions = evaluation_data["questions"]

print("Evaluation dataset loaded successfully!")
print("Total evaluation questions:", len(questions))
print("Total indexed chunks:", collection.count())

def calculate_precision_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Calculate Precision@K using the actual number
    of retrieved results, up to K.
    """

    top_k_ids = retrieved_ids[:k]

    if not top_k_ids:
        return 0.0

    relevant_retrieved = sum(
        1 for chunk_id in top_k_ids
        if chunk_id in relevant_ids
    )

    precision = relevant_retrieved / len(top_k_ids)

    return precision


# Test actual retrieval using the first evaluation question

test_question = questions[0]

print("\n========== ACTUAL RETRIEVAL TEST ==========")
print("Question:", test_question["question"])

classification = classify_query_intent(
    test_question["question"]
)

results = retrieve_chunks(
    query=test_question["question"],
    top_k=5,
    classification=classification
)

retrieved_ids = results["ids"][0]

print("\nRetrieved chunk IDs:")
for chunk_id in retrieved_ids:
    print(chunk_id)

print("\nExpected relevant chunk IDs:")
for chunk_id in test_question["relevant_chunk_ids"]:
    print(chunk_id)

precision = calculate_precision_at_k(
    retrieved_ids,
    test_question["relevant_chunk_ids"],
    k=5
)

print("\nActual Precision@5:", precision)


def calculate_recall_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Calculate Recall@K.
    """

    if not relevant_ids:
        return 0.0

    top_k_ids = retrieved_ids[:k]

    relevant_retrieved = sum(
        1 for chunk_id in top_k_ids
        if chunk_id in relevant_ids
    )

    recall = relevant_retrieved / len(relevant_ids)

    return recall


def calculate_reciprocal_rank(retrieved_ids, relevant_ids, k=5):
    """
    Calculate Reciprocal Rank for one query.
    """

    top_k_ids = retrieved_ids[:k]

    for rank, chunk_id in enumerate(top_k_ids, start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0



# Evaluate all questions in the evaluation dataset

precision_scores = []
recall_scores = []
reciprocal_rank_scores = []
evaluation_results = []

print("\n========== RAG RETRIEVAL EVALUATION ==========")

for question_data in questions:

    question_id = question_data["id"]
    query = question_data["question"]
    relevant_ids = question_data["relevant_chunk_ids"]

    print(f"\nEvaluating {question_id}: {query}")

    # Step 1: Classify the query
    classification = classify_query_intent(query)

    # Step 2: Retrieve relevant chunks
    results = retrieve_chunks(
        query=query,
        top_k=5,
        classification=classification
    )

    retrieved_ids = results["ids"][0]

    # Step 3: Calculate evaluation metrics
    precision = calculate_precision_at_k(
        retrieved_ids, relevant_ids, k=5
    )

    recall = calculate_recall_at_k(
        retrieved_ids, relevant_ids, k=5
    )

    reciprocal_rank = calculate_reciprocal_rank(
        retrieved_ids, relevant_ids, k=5
    )

    precision_scores.append(precision)
    recall_scores.append(recall)
    reciprocal_rank_scores.append(reciprocal_rank)

    print("Retrieved chunks:", len(retrieved_ids))
    print("Precision@5:", round(precision, 4))
    print("Recall@5:", round(recall, 4))
    print("Reciprocal Rank:", round(reciprocal_rank, 4))
    evaluation_results.append({
    "question_id": question_id,
    "question": query,
    "intent": classification["intent"],
    "retrieved_ids": retrieved_ids,
    "relevant_ids": relevant_ids,
    "precision_at_5": precision,
    "recall_at_5": recall,
    "reciprocal_rank": reciprocal_rank
})


# Calculate average evaluation metrics

total_questions = len(questions)

mean_precision = sum(precision_scores) / total_questions
mean_recall = sum(recall_scores) / total_questions
mean_reciprocal_rank = sum(reciprocal_rank_scores) / total_questions

print("\n========== FINAL EVALUATION RESULTS ==========")

print("Total questions evaluated:", total_questions)
print("Mean Precision@5:", round(mean_precision, 4))
print("Mean Recall@5:", round(mean_recall, 4))
print("Mean Reciprocal Rank (MRR):", round(mean_reciprocal_rank, 4))

# Display the weakest retrieval questions

evaluation_results.sort(
    key=lambda x: x["recall_at_5"]
)

print("\n========== LOWEST RECALL QUESTIONS ==========")

for result in evaluation_results[:5]:
    print("\nQuestion ID:", result["question_id"])
    print("Question:", result["question"])
    print("Precision@5:", round(result["precision_at_5"], 4))
    print("Recall@5:", round(result["recall_at_5"], 4))
    print("Reciprocal Rank:", round(result["reciprocal_rank"], 4))
    print("Intent:", result["intent"])
    print("Retrieved IDs:", result["retrieved_ids"])
    print("Expected IDs:", result["relevant_ids"])