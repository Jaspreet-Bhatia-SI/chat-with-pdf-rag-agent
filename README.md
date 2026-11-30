# Chat with PDF — Retrieval-Augmented Generation (RAG) Agent

Document question-answering pipeline built with **Python**, **LangChain**, **Hugging Face** sentence-transformer embeddings, and **Chroma** vector retrieval, featuring both a CLI (`main.py`) and a Streamlit web interface (`app.py`).

## Features
- **PDF Extraction & Overlapping Chunking (`rag_engine.py`)**: Extracts page-wise text using `pypdf` and splits content with configurable chunk size and overlap (`chunk_size=800`, `chunk_overlap=120`).
- **Semantic Vector Retrieval**: Embeds chunks with `sentence-transformers/all-MiniLM-L6-v2` via Hugging Face and indexes them in ChromaDB.
- **Grounded Generation**: Retrieves top-$k$ relevant chunks and answers strictly from retrieved PDF context using Groq (`GROQ_API_KEY`) or local Ollama (`llama3.2`).
- **Dual Interfaces**: Run interactively in terminal (`main.py`) or in browser via Streamlit (`app.py`).

## Setup & Usage
```bash
pip install -r requirements.txt

# CLI mode (single question or interactive chat)
python3 main.py sample.pdf -q "Summarize the methodology section."
python3 main.py sample.pdf

# Streamlit Web UI
streamlit run app.py
```
