
import json

from src.config import PROCESSED_DIR

from src.rag.retrieve_chunks import (
    collection,
    retrieve_chunks,
)

from src.rag.generate_answer import classify_query_intent


# ============================================================
# 1. LOAD EVALUATION DATASET
# ============================================================

EVALUATION_DATASET_PATH = (
    PROCESSED_DIR / "evaluation_dataset.json"
)

with open(EVALUATION_DATASET_PATH, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

questions = evaluation_data["questions"]

print("Evaluation dataset loaded successfully!")
print("Total evaluation questions:", len(questions))
print("Total indexed chunks:", collection.count())


# ============================================================
# 2. PRECISION@K
# ============================================================

def calculate_precision_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Calculate Precision@K.

    Uses the actual number of results returned, up to K.
    """

    top_k_ids = retrieved_ids[:k]

    if not top_k_ids:
        return 0.0

    relevant_retrieved = sum(
        1 for chunk_id in top_k_ids
        if chunk_id in relevant_ids
    )

    return relevant_retrieved / len(top_k_ids)


# ============================================================
# 3. RECALL@K
# ============================================================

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

    return relevant_retrieved / len(relevant_ids)


# ============================================================
# 4. RECIPROCAL RANK
# ============================================================

def calculate_reciprocal_rank(retrieved_ids, relevant_ids, k=5):
    """
    Calculate Reciprocal Rank for one query.
    """

    top_k_ids = retrieved_ids[:k]

    for rank, chunk_id in enumerate(top_k_ids, start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


# ============================================================
# 5. SET PRECISION
# ============================================================

def calculate_set_precision(retrieved_ids, relevant_ids):
    """
    Calculate precision across all retrieved chunks.
    """

    if not retrieved_ids:
        return 0.0

    relevant_count = sum(
        1 for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    )

    return relevant_count / len(retrieved_ids)


# ============================================================
# 6. SET RECALL
# ============================================================

def calculate_set_recall(retrieved_ids, relevant_ids):
    """
    Calculate recall across all retrieved chunks.
    """

    if not relevant_ids:
        return 0.0

    retrieved_set = set(retrieved_ids)
    relevant_set = set(relevant_ids)

    return len(retrieved_set & relevant_set) / len(relevant_set)


# ============================================================
# 7. EVALUATE ALL QUESTIONS
# ============================================================

precision_scores = []
recall_scores = []
reciprocal_rank_scores = []

set_precision_scores = []
set_recall_scores = []

evaluation_results = []

print("\n========== RAG RETRIEVAL EVALUATION ==========")

for question_data in questions:

    question_id = question_data["id"]
    query = question_data["question"]
    relevant_ids = question_data["relevant_chunk_ids"]

    print(f"\nEvaluating {question_id}: {query}")

    # Step 1: Classify user query
    classification = classify_query_intent(query)

    # Step 2: Retrieve chunks using actual RAG routing
    results = retrieve_chunks(
        query=query,
        top_k=5,
        classification=classification
    )

    retrieved_ids = results["ids"][0]

    # Step 3: Calculate ranking metrics
    precision = calculate_precision_at_k(
        retrieved_ids,
        relevant_ids,
        k=5
    )

    recall = calculate_recall_at_k(
        retrieved_ids,
        relevant_ids,
        k=5
    )

    reciprocal_rank = calculate_reciprocal_rank(
        retrieved_ids,
        relevant_ids,
        k=5
    )

    # Step 4: Calculate full-result metrics
    set_precision = calculate_set_precision(
        retrieved_ids,
        relevant_ids
    )

    set_recall = calculate_set_recall(
        retrieved_ids,
        relevant_ids
    )

    # Step 5: Store scores
    precision_scores.append(precision)
    recall_scores.append(recall)
    reciprocal_rank_scores.append(reciprocal_rank)

    set_precision_scores.append(set_precision)
    set_recall_scores.append(set_recall)

    evaluation_results.append({
        "question_id": question_id,
        "question": query,
        "intent": classification["intent"],
        "retrieved_ids": retrieved_ids,
        "relevant_ids": relevant_ids,
        "precision_at_5": precision,
        "recall_at_5": recall,
        "reciprocal_rank": reciprocal_rank,
        "set_precision": set_precision,
        "set_recall": set_recall
    })

    # Step 6: Print individual question results
    print("Intent:", classification["intent"])
    print("Retrieved chunks:", len(retrieved_ids))
    print("Precision@5:", round(precision, 4))
    print("Recall@5:", round(recall, 4))
    print("Reciprocal Rank:", round(reciprocal_rank, 4))
    print("Set Precision:", round(set_precision, 4))
    print("Set Recall:", round(set_recall, 4))


# ============================================================
# 8. CALCULATE MEAN EVALUATION METRICS
# ============================================================

total_questions = len(questions)

if total_questions == 0:
    raise ValueError("Evaluation dataset contains no questions.")

mean_precision = sum(precision_scores) / total_questions
mean_recall = sum(recall_scores) / total_questions

mean_reciprocal_rank = (
    sum(reciprocal_rank_scores) / total_questions
)

mean_set_precision = (
    sum(set_precision_scores) / total_questions
)

mean_set_recall = (
    sum(set_recall_scores) / total_questions
)


# ============================================================
# 9. DISPLAY FINAL EVALUATION RESULTS
# ============================================================

print("\n========== FINAL EVALUATION RESULTS ==========")

print("Total questions evaluated:", total_questions)

print("\n--- Ranking Metrics ---")
print("Mean Precision@5:", round(mean_precision, 4))
print("Mean Recall@5:", round(mean_recall, 4))
print("Mean Reciprocal Rank (MRR):", round(mean_reciprocal_rank, 4))

print("\n--- Full Retrieval Metrics ---")
print("Mean Set Precision:", round(mean_set_precision, 4))
print("Mean Set Recall:", round(mean_set_recall, 4))


# ============================================================
# 10. DISPLAY LOWEST RECALL QUESTIONS
# ============================================================

evaluation_results.sort(
    key=lambda x: x["recall_at_5"]
)

print("\n========== LOWEST RECALL QUESTIONS ==========")

for result in evaluation_results[:5]:

    print("\nQuestion ID:", result["question_id"])
    print("Question:", result["question"])
    print("Intent:", result["intent"])

    print("Precision@5:", round(result["precision_at_5"], 4))
    print("Recall@5:", round(result["recall_at_5"], 4))
    print("Reciprocal Rank:", round(result["reciprocal_rank"], 4))

    print("Set Precision:", round(result["set_precision"], 4))
    print("Set Recall:", round(result["set_recall"], 4))

    print("Retrieved IDs:", result["retrieved_ids"])
    print("Expected IDs:", result["relevant_ids"])


# ============================================================
# 11. SAVE EVALUATION RESULTS
# ============================================================

output_path = PROCESSED_DIR / "retrieval_evaluation_results.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "total_questions": total_questions,
            "metrics": {
                "mean_precision_at_5": mean_precision,
                "mean_recall_at_5": mean_recall,
                "mean_reciprocal_rank": mean_reciprocal_rank,
                "mean_set_precision": mean_set_precision,
                "mean_set_recall": mean_set_recall
            },
            "question_results": evaluation_results
        },
        file,
        indent=4
    )

print("\nEvaluation results saved to:")
print(output_path)
