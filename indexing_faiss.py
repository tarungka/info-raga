import json
from langchain_community.vectorstores import FAISS
from utils import get_bge_embeddings
import os

def load_chunked_documents(filepath="chunked_documents.json"):
    """Loads chunked documents from a JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)

def create_faiss_index(chunks, embeddings):
    """Creates a FAISS index and saves it to a local directory."""
    if not os.path.exists("faiss_index"):
        os.makedirs("faiss_index")

    vectorstore = FAISS.from_texts(chunks, embeddings)
    vectorstore.save_local("faiss_index")
    return vectorstore

if __name__ == "__main__":
    chunked_documents = load_chunked_documents()
    bge_embeddings = get_bge_embeddings()
    vectorstore = create_faiss_index(chunked_documents, bge_embeddings)
    print(f"Successfully created FAISS index with {vectorstore.index.ntotal} documents.")
