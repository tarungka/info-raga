import json
import chromadb
from utils import get_bge_embeddings

def load_chunked_documents(filepath="chunked_documents.json"):
    """Loads chunked documents from a JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)

def create_chroma_collection(chunks, embeddings):
    """Creates a ChromaDB collection and adds documents and embeddings."""
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection("rag_collection")
    collection.add(
        documents=chunks,
        ids=[str(i) for i in range(len(chunks))],
        embeddings=embeddings.embed_documents(chunks)
    )
    return collection

if __name__ == "__main__":
    chunked_documents = load_chunked_documents()
    bge_embeddings = get_bge_embeddings()
    collection = create_chroma_collection(chunked_documents, bge_embeddings)
    print(f"Successfully created ChromaDB collection with {collection.count()} documents.")
