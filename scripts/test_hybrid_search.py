
from src.rag.retrieve_chunks import model, collection

query = "Why is fuel adjustment included in the electricity bill?"

print("\nUser Query:", query)

# Step 1: Generate query embedding
query_embedding = model.encode(query).tolist()

print("\nQuery embedding dimensions:", len(query_embedding))


# Step 2: Metadata-only retrieval
metadata_results = collection.get(
    where={
        "section": {
            "$in": ["tariff_rules", "charge_definitions"]
        }
    },
    include=["documents", "metadatas"]
)

print("\n========== METADATA-ONLY RESULTS ==========")
print("Total chunks:", len(metadata_results["ids"]))

for i, document in enumerate(metadata_results["documents"]):
    print(f"\nChunk {i + 1}")
    print("Metadata:", metadata_results["metadatas"][i])
    print("Document:", document[:300])


# Step 3: Semantic-only retrieval
semantic_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=["documents", "metadatas", "distances"]
)

print("\n========== SEMANTIC-ONLY RESULTS ==========")

for i, document in enumerate(semantic_results["documents"][0]):
    print(f"\nRank: {i + 1}")
    print("Distance:", semantic_results["distances"][0][i])
    print("Metadata:", semantic_results["metadatas"][0][i])
    print("Document:", document[:300])


# Step 4: Hybrid retrieval
hybrid_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    where={
        "section": {
            "$in": ["tariff_rules", "charge_definitions"]
        }
    },
    include=["documents", "metadatas", "distances"]
)

print("\n========== HYBRID RESULTS ==========")

for i, document in enumerate(hybrid_results["documents"][0]):
    print(f"\nRank: {i + 1}")
    print("Distance:", hybrid_results["distances"][0][i])
    print("Metadata:", hybrid_results["metadatas"][0][i])
    print("Document:", document[:300])
