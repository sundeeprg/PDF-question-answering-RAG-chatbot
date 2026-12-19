PDF Question Answering RAG Chatbot

Project Overview

A Retrieval-Augmented Generation (RAG) chatbot that answers questions based on information extracted from PDF documents.

Technologies Used

- Python
- Ollama
- Qwen 27B (LLM)
- Nomic Embed Text (Embedding Model)
- ChromaDB
- PyPDF

Project Structure

- "documents/" – Contains the PDF documents.
- "chroma_db/" – Stores the vector database.
- "main.py" – Runs the RAG chatbot.
- "read_pdf.py" – Extracts text from PDF files.
- "vector_db.py" – Generates embeddings and stores documents in ChromaDB.
- "requirements.txt" – Lists Python dependencies.

How It Works

1. Extract text from PDF documents.
2. Split text into chunks.
3. Generate embeddings using Nomic Embed Text.
4. Store embeddings in ChromaDB.
5. Retrieve relevant information based on user questions.
6. Generate answers using the Qwen language model.

Installation

1. Install Python.

2. Install Ollama.

3. Download the required Ollama models.

4. Install Python dependencies:
   
   "pip install -r requirements.txt"

Run the Project

1. Prepare the vector database:
   
   "python vector_db.py"

2. Start the chatbot:
   
   "python main.py"

Project Goal

To demonstrate a basic Retrieval-Augmented Generation application that retrieves information from PDF documents and generates context-based answers.