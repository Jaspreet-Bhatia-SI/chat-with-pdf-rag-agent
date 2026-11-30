"""Streamlit Web UI for Chat with PDF (RAG Agent)."""

from __future__ import annotations

import tempfile
from pathlib import Path
import streamlit as st

from rag_engine import answer_question, build_vector_index, chunk_pages, extract_pdf_pages

st.set_page_config(page_title="Chat with PDF — RAG Agent", layout="wide")
st.title("Chat with PDF — Retrieval-Augmented Generation (RAG)")
st.caption("Upload a PDF document to chunk, embed with Hugging Face, and ask grounded questions.")

uploaded = st.file_uploader("Upload PDF", type=["pdf"])
if uploaded is not None:
    if st.session_state.get("indexed_name") != uploaded.name:
        with st.spinner("Extracting text and building semantic index..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.read())
                tmp_path = Path(tmp.name)
            pages = extract_pdf_pages(tmp_path)
            chunks = chunk_pages(pages)
            st.session_state["vectorstore"] = build_vector_index(chunks)
            st.session_state["indexed_name"] = uploaded.name
            st.session_state["chunk_count"] = len(chunks)
    st.success(f"Indexed {st.session_state['chunk_count']} chunks from {uploaded.name}.")

    question = st.text_input("Ask a question about this PDF:")
    if question:
        with st.spinner("Retrieving relevant context and generating answer..."):
            answer, sources = answer_question(st.session_state["vectorstore"], question)
        st.markdown("### Answer")
        st.write(answer)
        with st.expander("Retrieved PDF Context"):
            for page_num, snippet in sources:
                st.markdown(f"**Page {page_num}:** {snippet}")
