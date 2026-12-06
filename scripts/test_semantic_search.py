
from src.rag.retrieve_chunks import model, collection


query = "Why is fuel adjustment included in the electricity bill?"

print("\nUser Query:", query)

# Step 1: Convert query into an embedding
query_embedding = model.encode(query).tolist()

print("\nQuery embedding generated.")
print("Embedding dimensions:", len(query_embedding))

# Step 2: Search ChromaDB using vector similarity
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=[
        "documents",
        "metadatas",
        "distances"
    ]
)

# Step 3: Display retrieved chunks
print("\n========== SEMANTIC SEARCH RESULTS ==========")

for i, document in enumerate(results["documents"][0]):

    print(f"\nRank: {i + 1}")
    print("Distance:", results["distances"][0][i])
    print("Metadata:", results["metadatas"][0][i])
    print("Document:")
    print(document)
