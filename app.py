
from src.rag.retrieve_chunks import retrieve_chunks
from src.rag.generate_answer import generate_answer


def main():

    # 1. Get user question
    question = input("\nAsk your utility billing question: ")

    # 2. Retrieve relevant documents
    results = retrieve_chunks(question)

    documents = results.get("documents", [])

    # Handle ChromaDB query response format
    if documents and isinstance(documents[0], list):
        documents = documents[0]

    # 3. Check whether documents were retrieved
    if not documents:
        print("\nNo relevant information found.")
        return

    # 4. Combine retrieved documents into context
    context = "\n\n".join(documents)

    # 5. Generate answer using Groq LLM
    answer = generate_answer(
        context=context,
        question=question
    )

    # 6. Display final answer
    print("\n========== FINAL RAG ANSWER ==========")
    print(answer)


if __name__ == "__main__":
    main()
