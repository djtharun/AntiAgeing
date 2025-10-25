import os
from typing import List

# --- Configuration ---
VECTOR_DB_PATH = "./chroma_db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # A fast, small embedding model
OLLAMA_MODEL_NAME = "biomistral:7b-q4km"   # Assumed name in Ollama
CONTEXT_CHUNKS = 4                         # Number of context chunks to retrieve

# --- Component Initialization (Conceptual) ---
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings, HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Use HuggingFaceEmbeddings for indexing (fast and reliable)
# Note: Ensure the same model is used for query embedding and data ingestion!
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={'device': 'cpu'} # Adjust to 'cuda' if using GPU
)

# Initialize ChromaDB (or your choice of Vector DB)
# The database will be created/loaded from the path
vectorstore = Chroma(
    collection_name="personalized_data", 
    embedding_function=embedding_model, 
    persist_directory=VECTOR_DB_PATH
)