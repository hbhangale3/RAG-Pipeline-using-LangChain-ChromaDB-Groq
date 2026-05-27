# RAG Pipeline using LangChain + ChromaDB + Groq

A beginner-friendly Retrieval-Augmented Generation (RAG) pipeline built using LangChain, ChromaDB, HuggingFace embeddings, and Groq-hosted Llama models.

This project demonstrates the complete flow of:
- Document ingestion
- Text chunking
- Embedding generation
- Vector database storage
- Semantic retrieval
- LLM-based response generation

---

# Project Architecture

```text
Documents
    ↓
DirectoryLoader
    ↓
Text Splitting
    ↓
Embeddings
    ↓
ChromaDB Vector Store
    ↓
Retriever
    ↓
LLM (Groq Llama)
    ↓
Generated Answer
```

---

# Tech Stack

- Python
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Sentence Transformers
- Groq LLM API
- Unstructured
- NLTK

---

# Features

- Load documents recursively from a directory
- Chunk large documents into smaller segments
- Generate semantic embeddings
- Store embeddings in ChromaDB
- Retrieve relevant chunks using vector similarity search
- Generate grounded responses using Groq-hosted Llama models
- Return source documents along with generated answers

---

# Project Structure

```text
RAG_pipeline/
│
├── docs/                     # Raw documents
├── vector_db/                # Persisted ChromaDB storage
├── rag_doc_ingestion.py      # Document ingestion + vector DB creation
├── rag_retrieval.py          # Retrieval + generation pipeline
├── requirements.txt
├── .env
└── README.md
```

---

# Installation

## 1. Clone Repository

```bash
git clone <your_repo_url>
cd RAG_pipeline
```

---

## 2. Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# System Dependencies

## macOS

```bash
brew install poppler tesseract
```

## Ubuntu/Linux

```bash
sudo apt install poppler-utils tesseract-ocr
```

These are required for:
- PDF parsing
- OCR support
- document extraction using `unstructured`

---

# Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

---

# Requirements

```text
python-dotenv
langchain-community
langchain-text-splitters
langchain-huggingface
chromadb
langchain-chroma
langchain-groq
sentence-transformers
unstructured
unstructured[pdf]
nltk
```

---

# Step 1 — Document Ingestion

Run:

```bash
python rag_doc_ingestion.py
```

This script:
- Loads documents from `docs/`
- Splits them into chunks
- Generates embeddings
- Stores them inside ChromaDB

---

# Step 2 — Retrieval & Generation

Run:

```bash
python rag_retrieval.py
```

This script:
- Connects to persisted ChromaDB
- Retrieves semantically relevant chunks
- Sends context to the LLM
- Generates final grounded response

---

# Example Query

```text
How do Transformers handle long-range dependencies?
```

The retriever fetches relevant chunks from the vector database, and the LLM generates a contextual answer grounded in retrieved knowledge.

---

# Future Improvements

- Streamlit UI
- Conversational memory
- Hybrid search
- Metadata filtering
- LangGraph implementation
- Source citations in UI
- Multi-document support
- Dockerization
- FastAPI deployment

---

# Important Note

Do NOT upload:
- `.venv/`
- `.env`
- `vector_db/`

to GitHub.

Add them to `.gitignore`.

---

# .gitignore

```gitignore
.venv/
.env
vector_db/
__pycache__/
*.pyc
```

---

# Learning Outcome

This project demonstrates the foundational architecture behind modern AI applications such as:
- enterprise chatbots
- AI assistants
- document Q&A systems
- knowledge retrieval systems
- production RAG pipelines

using LangChain and vector databases.
