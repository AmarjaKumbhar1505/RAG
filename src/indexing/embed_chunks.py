
import json
import chromadb
from sentence_transformers import SentenceTransformer

# ----------------------------------
# 1. Configuration
# ----------------------------------

from src.config import (
    CHUNKS_PATH as INPUT_FILE,
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL as MODEL_NAME,
    EMBED_BATCH_SIZE as BATCH_SIZE,
)


# ----------------------------------
# 2. Load embedding model
# ----------------------------------

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully!")


# ----------------------------------
# 3. Load account chunks
# ----------------------------------

def load_chunks():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"Total chunks loaded: {len(chunks)}")

    return chunks


# ----------------------------------
# 4. Initialize ChromaDB
# ----------------------------------

def initialize_chroma():

    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Utility bill account embeddings"}
    )

    print("ChromaDB initialized successfully!")

    return collection


# ----------------------------------
# 5. Generate embeddings
# ----------------------------------

def generate_embeddings(chunks, collection):

    valid_chunks = [
        chunk for chunk in chunks
        if chunk.get("text", "").strip()
    ]

    print(f"Chunks to embed: {len(valid_chunks)}")

    for start in range(0, len(valid_chunks), BATCH_SIZE):

        batch = valid_chunks[start:start + BATCH_SIZE]

        # Extract text
        documents = [
            chunk["text"]
            for chunk in batch
        ]

        # Generate embeddings
        embeddings = model.encode(
            documents,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # Extract unique chunk IDs
        ids = [
            chunk["chunk_id"]
            for chunk in batch
        ]

        # Prepare metadata
        metadatas = []

        for chunk in batch:

            metadata = chunk.get("metadata", {}).copy()

            # ChromaDB metadata values should be scalar.
            # Convert page number lists into strings.
            if isinstance(metadata.get("page_numbers"), list):
                metadata["page_numbers"] = ",".join(
                    map(str, metadata["page_numbers"])
                )

            metadata["account_id"] = chunk.get(
                "account_id", ""
            )

            metadata["location"] = chunk.get(
                "location", ""
            )

            metadatas.append(metadata)

        # Store documents and embeddings
        collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas
        )

        print(
            f"Processed {min(start + BATCH_SIZE, len(valid_chunks))}"
            f"/{len(valid_chunks)} chunks"
        )

    print("\nEmbedding generation completed!")


# ----------------------------------
# 6. Verify vector database
# ----------------------------------

def verify_collection(collection):

    total_records = collection.count()

    print("\n========== VECTOR DB SUMMARY ==========")

    print(f"Collection: {COLLECTION_NAME}")

    print(f"Total stored embeddings: {total_records}")

    print(f"Embedding model: {MODEL_NAME}")

    print("=======================================")


# ----------------------------------
# 7. Main execution
# ----------------------------------

def main():

    chunks = load_chunks()

    collection = initialize_chroma()

    generate_embeddings(
        chunks,
        collection
    )

    verify_collection(collection)


if __name__ == "__main__":
    main()
