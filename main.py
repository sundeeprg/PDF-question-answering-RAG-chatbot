import chromadb
import ollama

# Connect to vector database
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(
    name="company_policy_ollama"
)

print("Company Policy RAG Chatbot")
print("Type 'exit' to quit.")

while True:
    question = input("\nAsk your question: ")

    if question.lower() == "exit":
        break

    # Convert question into embedding
    response = ollama.embed(
        model="nomic-embed-text",
        input=question
    )

    query_embedding = response["embeddings"][0]

    # Retrieve relevant documents
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2
    )

    context = "\n".join(results["documents"][0])

    # Generate answer using Llama
    answer = ollama.chat(
        model="qwen3.8:27b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only using the supplied context. "
                    "If the answer is unavailable, say you don't know."
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ]
    )

    print("\nChatbot:", answer["message"]["content"])