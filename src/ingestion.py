import os
import shutil
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

VECTOR_STORE_DIR = "./vector_store"
HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=HF_EMBEDDING_MODEL)

def check_existing_vector_store():
    """Check if the vector store exists, and return it. Otherwise, return None."""
    if os.path.exists(VECTOR_STORE_DIR) and os.listdir(VECTOR_STORE_DIR):
        try:
            vector_db = FAISS.load_local(VECTOR_STORE_DIR, get_embeddings(), allow_dangerous_deserialization=True)
            return vector_db
        except Exception as e:
            print(f"Error loading existing vector store: {e}")
            return None
    return None

def is_kb_empty() -> bool:
    """Check if the knowledge base directory exists and has files."""
    return not (os.path.exists(VECTOR_STORE_DIR) and os.path.isdir(VECTOR_STORE_DIR) and len(os.listdir(VECTOR_STORE_DIR)) > 0)

def process_pdfs(file_paths: List[str]) -> bool:
    """Process a list of PDF file paths, split them, embed them, and save to local FAISS store."""
    if not file_paths:
        return False
        
    all_docs = []
    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        all_docs.extend(docs)
    
    if not all_docs:
        return False
        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        add_start_index=True
    )
    splits = text_splitter.split_documents(all_docs)
    
    # Create and save Vector DB
    vector_db = FAISS.from_documents(splits, get_embeddings())
    
    # Overwrite if exists
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
        
    vector_db.save_local(VECTOR_STORE_DIR)
    return True

def clear_vector_store() -> bool:
    """Clear the local vector store."""
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
        return True
    return False
