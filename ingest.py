import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings

def ingest_documents(pdf_path: str, collection_name: str):
    print(f"--- Ingesting {pdf_path} into collection: {collection_name} ---")
    
    # 1. Load
    loader = PyPDFLoader(pdf_path)
    raw_docs = loader.load()
    
    # 2. Split
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(raw_docs)
    
    # 3. Index to Qdrant
    # We read keys from os.environ, which app.py sets
    QdrantVectorStore.from_documents(
        docs,
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_KEY"),
        collection_name=collection_name
    )
    print("--- Ingestion Complete ---")