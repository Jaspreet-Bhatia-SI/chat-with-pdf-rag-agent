"""Modular RAG engine for PDF chunking, vector indexing, and grounded QA."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader


@dataclass
class TextChunk:
    """Represents a text chunk extracted from a PDF page."""

    page: int
    content: str


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract plain text per page from a PDF file."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((idx, text))
    return pages


def chunk_pages(
    pages: Iterable[tuple[int, str]],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """Split extracted PDF pages into overlapping character chunks."""
    if chunk_size <= chunk_overlap:
        raise ValueError("chunk_size must be larger than chunk_overlap.")
    step = chunk_size - chunk_overlap
    chunks: list[TextChunk] = []
    for page_num, text in pages:
        for start in range(0, len(text), step):
            segment = text[start : start + chunk_size].strip()
            if segment:
                chunks.append(TextChunk(page=page_num, content=segment))
            if start + chunk_size >= len(text):
                break
    return chunks


def build_vector_index(
    chunks: list[TextChunk],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    """Build an in-memory Chroma vector store using Hugging Face embeddings."""
    from langchain_core.documents import Document
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    docs = [
        Document(page_content=c.content, metadata={"page": c.page})
        for c in chunks
    ]
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return Chroma.from_documents(documents=docs, embedding=embeddings)


def answer_question(
    vectorstore,
    question: str,
    top_k: int = 4,
    llm_model: str = "llama3.2",
) -> tuple[str, list[tuple[int, str]]]:
    """Retrieve top-k chunks and generate a grounded answer using LangChain + Ollama/Groq."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    docs = vectorstore.similarity_search(question, k=top_k)
    sources = [(int(d.metadata.get("page", 0)), d.page_content) for d in docs]
    context = "\n\n".join(f"[Page {p}]\n{txt}" for p, txt in sources)

    prompt = ChatPromptTemplate.from_template(
        "Answer the question strictly using the PDF context below.\n"
        "If the context does not contain the answer, say so clearly.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        llm = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0)
    else:
        from langchain_community.chat_models import ChatOllama

        llm = ChatOllama(model=llm_model, temperature=0)

    chain = prompt | llm | StrOutputParser()
    reply = chain.invoke({"context": context, "question": question})
    return reply.strip(), sources
