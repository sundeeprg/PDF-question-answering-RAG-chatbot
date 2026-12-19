import chromadb
from sentence_transformers import SentenceTransformer

# Step 1: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Sample documents
documents = [
    "Employees receive 20 days of annual leave.",
    "Employees receive 10 days of sick leave.",
    "Work from home is allowed 2 days per week.",
    "Standard working hours are 9 AM to 6 PM."
]

# Step 3: Generate embeddings
embeddings = model.encode(documents)

# Step 4: Create ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Step 5: Create a collection
collection = client.get_or_create_collection(
    name="company_policy"
)

# Step 6: Store documents and embeddings
collection.upsert(
    ids=["doc1", "doc2", "doc3", "doc4"],
    documents=documents,
    embeddings=embeddings.tolist()
)

print("Documents stored successfully!")

# Step 7: Check stored records
print("Total records:", collection.count())

# Step 8: Ask a question

query = "How many vacation days can employees take?"

# Step 9: Convert question into embedding

query_embedding = model.encode(query)

# Step 10: Search ChromaDB

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=2
)

# Step 11: Display retrieved documents

print("\nUser Question:", query)

print("\nRetrieved Documents:")

for document in results["documents"][0]:
    print("-", document)
    
    
import chromadb
import ollama

# Step 1: Our company policy documents
documents = [
    "Employees receive 20 days of annual leave.",
    "Employees receive 10 days of sick leave.",
    "Work from home is allowed 2 days per week.",
    "Standard working hours are 9 AM to 6 PM."
]

# Step 2: Generate embeddings using Ollama
response = ollama.embed(
    model="nomic-embed-text",
    input=documents
)

embeddings = response["embeddings"]

# Step 3: Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# Step 4: Create a new collection
collection = client.get_or_create_collection(
    name="company_policy_ollama"
)

# Step 5: Store documents and embeddings
collection.upsert(
    ids=["doc1", "doc2", "doc3", "doc4"],
    documents=documents,
    embeddings=embeddings
)

# Step 6: Display results
print("Total embeddings:", len(embeddings))
print("Vector dimensions:", len(embeddings[0]))
print("Documents stored:", collection.count())