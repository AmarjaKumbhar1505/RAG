
import re
import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K,
    LOCATIONS,
)


# --------------------------------------------------
# 1. INITIALIZE EMBEDDING MODEL AND CHROMADB
# --------------------------------------------------

print("Loading embedding model...")
model = SentenceTransformer(EMBEDDING_MODEL)

client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

collection = client.get_collection(name=COLLECTION_NAME)

print("Connected to ChromaDB!")
print("Total stored chunks:", collection.count())


# --------------------------------------------------
# 2. EXTRACT ACCOUNT ID FROM USER QUERY
# --------------------------------------------------

def extract_account_id(query):

    match = re.search(r"\bCHILD-\d{3}\b", query.upper())

    if match:
        return match.group(0)

    return None


# --------------------------------------------------
# 3. EXTRACT LOCATION FROM USER QUERY
# --------------------------------------------------

def extract_location(query):

    for location in LOCATIONS:

        if location.lower() in query.lower():
            return location

    return None


# --------------------------------------------------
# 4. NORMALIZE CHROMADB RESULTS
# --------------------------------------------------

def normalize_results(results):

    normalized = {}

    for field in ["ids", "documents", "metadatas", "distances"]:

        values = results.get(field)

        if values is None:
            normalized[field] = []
            continue

        # collection.query() returns nested lists.
        # collection.get() returns flat lists.
        if values and isinstance(values[0], list):
            values = values[0]

        normalized[field] = values

    return normalized


# --------------------------------------------------
# 5. RETRIEVE CHUNKS USING METADATA FILTERS
# --------------------------------------------------

def retrieve_filtered_chunks(where):

    return collection.get(
        where=where,
        include=["documents", "metadatas"]
    )


def retrieve_filtered_semantic_chunks(query, where, top_k=TOP_K):
    """
    Retrieve chunks using metadata filtering
    followed by semantic similarity ranking.
    """

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        where=where,
        include=["documents", "metadatas", "distances"]
    )

    return results

# --------------------------------------------------
# 6. RETRIEVE CHUNKS
# --------------------------------------------------

def retrieve_chunks(query, top_k=TOP_K, classification=None):

    account_id = extract_account_id(query)
    location = extract_location(query)

    # Store retrieved chunks using their unique ChromaDB IDs.
    # This prevents duplicate chunks during combined retrieval.
    retrieved_chunks = {}

    def add_results(results):

        normalized = normalize_results(results)

        ids = normalized["ids"]
        documents = normalized["documents"]
        metadatas = normalized["metadatas"]

        for i, document in enumerate(documents):

            chunk_id = ids[i] if i < len(ids) else f"unknown-{len(retrieved_chunks)}"

            if chunk_id not in retrieved_chunks:

                metadata = (
                    metadatas[i]
                    if i < len(metadatas)
                    else {}
                )

                retrieved_chunks[chunk_id] = {
                    "document": document,
                    "metadata": metadata
                }

    # --------------------------------------------------
    # ROUTE 1: CLASSIFICATION-BASED RETRIEVAL
    # --------------------------------------------------

    if classification is not None:

        print("\n========== RETRIEVAL ROUTING ==========")

        print("Intent:", classification["intent"])

        if classification["needs_parent_summary"]:
            print("Retrieving parent billing summary...")

            results = retrieve_filtered_chunks({
                "section": "billing_summary"
            })

            add_results(results)

        if classification["needs_reconciliation"]:
            print("Retrieving reconciliation notes...")

            results = retrieve_filtered_chunks({
                "section": "reconciliation_notes"
            })

            add_results(results)

        
        # Specific child account.
        if classification["needs_account_data"]:

            if account_id:

                print("Retrieving account:", account_id)

                results = retrieve_filtered_chunks(
                    {"account_id": account_id}
                )

                add_results(results)

            else:
                print("Warning: No child account ID found in query.")

        # All accounts belonging to a location.
        if classification["needs_location_data"]:

            if location:

                print("Retrieving location:", location)

                results = retrieve_filtered_chunks(
                    {"location": location}
                )

                add_results(results)

            else:
                print("Warning: No supported location found in query.")

        # Tariff rules.
        if classification["needs_tariff"]:
            print("Retrieving tariff rules using filtered semantic search...")
            results = retrieve_filtered_semantic_chunks(
            query=query,
            where={"section": "tariff_rules"},
            top_k=top_k)
            add_results(results)

        # Charge definitions.
        if classification["needs_charge_definitions"]:
            print("Retrieving charge definitions using filtered semantic search...")
            results = retrieve_filtered_semantic_chunks(
                query=query,
                where={"section": "charge_definitions"},
                top_k=top_k
            )
            add_results(results)

        # If classification requested no specific data,
        # use semantic search as a fallback.
        if not retrieved_chunks:

            print("No filtered chunks found.")
            print("Falling back to semantic similarity search.")

            query_embedding = model.encode(query).tolist()

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, collection.count()),
                include=[
                    "documents",
                    "metadatas",
                    "distances"
                ]
            )

            add_results(results)

    # --------------------------------------------------
    # ROUTE 2: LEGACY RETRIEVAL WITHOUT CLASSIFICATION
    # --------------------------------------------------

    else:

        if account_id:

            print("\nUsing account metadata filter:", account_id)

            results = retrieve_filtered_chunks(
                {"account_id": account_id}
            )

            add_results(results)

        elif location:

            print("\nUsing location metadata filter:", location)

            results = retrieve_filtered_chunks(
                {"location": location}
            )

            add_results(results)

        else:

            print("\nUsing semantic similarity search")

            query_embedding = model.encode(query).tolist()

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, collection.count()),
                include=[
                    "documents",
                    "metadatas",
                    "distances"
                ]
            )

            add_results(results)

    # --------------------------------------------------
    # 7. CONVERT RESULTS INTO A CONSISTENT STRUCTURE
    # --------------------------------------------------

    final_ids = []
    final_documents = []
    final_metadatas = []

    for chunk_id, chunk in retrieved_chunks.items():

        final_ids.append(chunk_id)
        final_documents.append(chunk["document"])
        final_metadatas.append(chunk["metadata"])

    final_results = {
        "ids": [final_ids],
        "documents": [final_documents],
        "metadatas": [final_metadatas]
    }

    print("\n========== RETRIEVAL SUMMARY ==========")
    print("Total retrieved chunks:", len(final_documents))

    # --------------------------------------------------
    # 8. DEBUG OUTPUT
    # --------------------------------------------------

    for i, document in enumerate(final_documents):

        print(f"\n========== RETRIEVED CHUNK {i + 1} ==========")
        print(document)
        print("Metadata:", final_metadatas[i])

    return final_results


# --------------------------------------------------
# 9. GET DOCUMENTS FROM RESULTS
# --------------------------------------------------

def get_documents(results):

    documents = results.get("documents", [])

    if documents and isinstance(documents[0], list):
        documents = documents[0]

    return documents


# --------------------------------------------------
# 10. EXTRACT TOTAL UNITS FROM ACCOUNT CHUNK
# --------------------------------------------------

def extract_total_units(document):

    match = re.search(
        r"Total Units\s*\n([\d,]+)\s*kWh",
        document,
        re.IGNORECASE
    )

    if match:

        return int(match.group(1).replace(",", ""))

    return None


# --------------------------------------------------
# 11. CALCULATE LOCATION CONSUMPTION
# --------------------------------------------------

def calculate_location_consumption(results):

    documents = get_documents(results)

    total_consumption = 0
    account_count = 0
    account_details = []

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

            account_details.append({
                "account_id": account_id,
                "total_units": units
            })

    return {
        "account_count": account_count,
        "total_consumption": total_consumption,
        "account_details": account_details
    }
