import streamlit as st
import tempfile
import os

from rag.loader import load_pdf
from rag.splitter import split_documents
from rag.embeddings import get_embeddings
from rag.vectorstore import create_vectorstore
from rag.retriever import get_retriever
from rag.chain import build_rag_chain
from dotenv import load_dotenv
load_dotenv()


st.set_page_config(page_title="Modular RAG PDF Reader")

st.title("📚 RAG PDF Q&A (GPT-5-Nano)")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    st.info("Processing PDF...")

    documents = load_pdf(temp_path)
    chunks = split_documents(documents)
    embeddings = get_embeddings()
    vectorstore = create_vectorstore(chunks, embeddings)
    retriever = get_retriever(vectorstore)
    qa_chain = build_rag_chain(retriever)

    st.success("PDF Processed Successfully!")

    query = st.text_input("Ask a question about the document")

    if query:
        with st.spinner("Generating answer..."):
            result = qa_chain({"query": query})

        st.subheader("Answer:")
        st.write(result["result"])

        with st.expander("Source Chunks"):
            for doc in result["source_documents"]:
                st.write(doc.page_content)
