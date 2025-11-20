import json
import chromadb
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

def load_chunked_documents(filepath="chunked_documents.json"):
    """Loads chunked documents from a JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)

def get_bge_embeddings(model_name="BAAI/bge-base-en-v1.5", model_kwargs={'device': 'cpu'}, encode_kwargs={'normalize_embeddings': True}):
    """Initializes and returns BGE embeddings from HuggingFace."""
    return HuggingFaceBgeEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

def create_chroma_collection(chunks, embeddings):
    """Creates a ChromaDB collection and adds documents and embeddings."""
    client = chromadb.Client()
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
