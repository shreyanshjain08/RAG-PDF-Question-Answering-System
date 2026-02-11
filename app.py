import os
import streamlit as st
from dotenv import load_dotenv

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)


# Load API Key
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

st.title("📄 RAG PDF Question Answering System")


# Upload PDF

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:

    # Save file temporarily
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF Uploaded Successfully!")

    # Load PDF
  
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # ---------------------------
    # Split into chunks
    # ---------------------------
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    docs = text_splitter.split_documents(documents)

    # Create Embeddings

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )


    # Create Vector Store

    vectorstore = FAISS.from_documents(docs, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Create Prompt

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
Use only the provided context to answer the question.
If the answer is not available, say "I don't know."

Context:
{context}

Question:
{question}

Answer:
"""
    )


    # Load Gemini Model
    llm = ChatGoogleGenerativeAI(
        model="gemini-pro",
        temperature=0.2
    )


    # Create RAG Chain
   
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )


    # Ask Question

    query = st.text_input("Ask a question from the PDF")

    if query:
        response = qa_chain.run(query)
        st.write("### Answer:")
        st.write(response)
