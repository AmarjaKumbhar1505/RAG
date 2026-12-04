
import re
import chromadb
from sentence_transformers import SentenceTransformer

# =====================================================
# 1. CONFIGURATION
# =====================================================

from src.config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL as MODEL_NAME,
    TOP_K,
    LOCATIONS,
)


# =====================================================
# 2. LOAD EMBEDDING MODEL
# =====================================================

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)


# =====================================================
# 3. CONNECT TO CHROMADB
# =====================================================

client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Connected to ChromaDB!")
print("Total stored chunks:", collection.count())


# =====================================================
# 4. EXTRACT ACCOUNT ID
# =====================================================

def extract_account_id(query):

    match = re.search(
        r"\bCHILD-\d{3}\b",
        query.upper()
    )

    if match:
        return match.group(0)

    return None


# =====================================================
# 5. EXTRACT LOCATION
# =====================================================

def extract_location(query):

    for location in LOCATIONS:

        if location.lower() in query.lower():
            return location

    return None


# =====================================================
# 6. RETRIEVAL FUNCTION
# =====================================================

def retrieve_chunks(query, top_k=TOP_K):

    account_id = extract_account_id(query)

    location = extract_location(query)

    # ---------------------------------------------
    # CASE 1: SPECIFIC ACCOUNT ID
    # ---------------------------------------------

    if account_id:

        print(
            f"\nUsing account metadata filter: {account_id}"
        )

        results = collection.get(
            where={
                "account_id": account_id
            },
            include=[
                "documents",
                "metadatas"
            ]
        )

    # ---------------------------------------------
    # CASE 2: SPECIFIC LOCATION
    # ---------------------------------------------

    elif location:

        print(
            f"\nUsing location metadata filter: {location}"
        )

        results = collection.get(
            where={
                "location": location
            },
            include=[
                "documents",
                "metadatas"
            ]
        )

    # ---------------------------------------------
    # CASE 3: NORMAL SEMANTIC SEARCH
    # ---------------------------------------------

    else:

        print("\nUsing semantic similarity search")

        query_embedding = model.encode(
            query
        ).tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(
                top_k,
                collection.count()
            ),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

    return results


# =====================================================
# 7. EXTRACT TOTAL UNITS
# =====================================================

def extract_total_units(document):

    match = re.search(
        r"Total Units\s*\n([\d,]+)\s*kWh",
        document,
        re.IGNORECASE
    )

    if match:

        return int(
            match.group(1).replace(",", "")
        )

    return None


# =====================================================
# 8. CALCULATE LOCATION CONSUMPTION
# =====================================================

def calculate_location_consumption(results):

    documents = results.get("documents", [])

    # collection.get() returns a flat list.
    # collection.query() returns a nested list.
    if documents and isinstance(documents[0], list):
        documents = documents[0]

    total_consumption = 0
    account_count = 0

    print("\n========== ACCOUNT CONSUMPTION ==========")

    for document in documents:

        account_id_match = re.search(
            r"Account:\s*(CHILD-\d{3})",
            document
        )

        if not account_id_match:
            continue

        account_id = account_id_match.group(1)

        units = extract_total_units(document)

        if units is not None:

            account_count += 1
            total_consumption += units

            print(
                f"{account_id}: {units:,} kWh"
            )

    print("\n========== AGGREGATE RESULT ==========")

    print("Accounts found:", account_count)

    print(
        f"Total consumption: {total_consumption:,} kWh"
    )

    return total_consumption


# =====================================================
# 9. MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    query = input(
        "\nEnter your billing question: "
    )

    results = retrieve_chunks(query)

    documents = results.get("documents", [])

    # Normalize query results
    if documents and isinstance(documents[0], list):
        documents = documents[0]

    if not documents:

        print("\nNo matching chunks found.")

    else:

        print("\n========== SEARCH RESULTS ==========")

        for i, document in enumerate(documents):

            print(f"\nResult {i + 1}")

            print("\nDocument:")
            print(document)

            print("\nMetadata:")
            if "metadatas" in results:

                metadatas = results["metadatas"]

                if metadatas and isinstance(metadatas[0], list):
                    metadata = metadatas[0][i]
                else:
                    metadata = metadatas[i]

                print(metadata)

            print("-----------------------------------")

        # Calculate consumption for location queries
        location = extract_location(query)

        if location:

            calculate_location_consumption(results)
