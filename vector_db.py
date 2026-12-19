import chromadb
import ollama
from pypdf import PdfReader

# Step 1: Read PDF
pdf_path = "documents/company_policy.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    text += page.extract_text() or ""

print("PDF text extracted successfully!")

# Step 2: Split text into chunks
chunk_size = 100
words = text.split()

chunks = []

for i in range(0, len(words), chunk_size):
    chunk = " ".join(words[i:i + chunk_size])
    chunks.append(chunk)

print("Total chunks:", len(chunks))

# Step 3: Generate embeddings
response = ollama.embed(
    model="nomic-embed-text",
    input=chunks
)

embeddings = response["embeddings"]

# Step 4: Connect to ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Step 5: Create collection
collection = client.get_or_create_collection(
    name="company_policy_ollama"
)

# Step 6: Store chunks and embeddings
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings
)

print("Total embeddings:", len(embeddings))
print("Vector dimensions:", len(embeddings[0]))
print("Documents stored:", collection.count())
