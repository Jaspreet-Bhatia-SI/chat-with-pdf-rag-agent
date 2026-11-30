#!/usr/bin/env python3
"""Chat with PDF (RAG Agent) CLI entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_engine import answer_question, build_vector_index, chunk_pages, extract_pdf_pages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chat with PDF using LangChain + Hugging Face RAG"
    )
    parser.add_argument("pdf", nargs="?", type=Path, help="Path to PDF file")
    parser.add_argument("-q", "--question", help="Ask a single question and exit")
    parser.add_argument("--chunk-size", type=int, default=800, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=120, help="Chunk overlap in characters")
    parser.add_argument("-k", "--top-k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument("--model", default="llama3.2", help="Local Ollama model name (or set GROQ_API_KEY)")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    pdf_path = args.pdf or Path(input("Enter path to PDF: ").strip().strip('"').strip("'"))
    try:
        pages = extract_pdf_pages(pdf_path)
        if not pages:
            print("No extractable text found in PDF.", file=sys.stderr)
            return 1
        chunks = chunk_pages(pages, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        print(f"Indexed {len(chunks)} chunks from {len(pages)} pages. Building embeddings...")
        vectorstore = build_vector_index(chunks)
    except Exception as exc:
        print(f"Error preparing PDF index: {exc}", file=sys.stderr)
        return 1

    if args.question:
        answer, sources = answer_question(vectorstore, args.question, top_k=args.top_k, llm_model=args.model)
        print(f"\nAnswer:\n{answer}\n")
        print("Retrieved Pages:", ", ".join(str(p) for p, _ in sources))
        return 0

    print("\nInteractive PDF RAG Chat (type 'quit' to exit)")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"quit", "exit", "q"}:
            break
        answer, sources = answer_question(vectorstore, q, top_k=args.top_k, llm_model=args.model)
        print(f"\nAnswer:\n{answer}")
        print("Sources (Pages):", ", ".join(str(p) for p, _ in sources))
    return 0


if __name__ == "__main__":
    sys.exit(main())
