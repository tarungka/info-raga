import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_documents(filepath="evaluation_data.json"):
    """Loads documents from a JSON file."""
    with open(filepath, "r") as f:
        data = json.load(f)
    return [item["fact"] for item in data]

def chunk_documents(documents, chunk_size=512, chunk_overlap=50):
    """Splits documents into chunks using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = text_splitter.create_documents(documents)
    return [chunk.page_content for chunk in chunks]

def save_chunked_documents(chunks, filepath="chunked_documents.json"):
    """Saves chunked documents to a JSON file."""
    with open(filepath, "w") as f:
        json.dump(chunks, f, indent=2)

if __name__ == "__main__":
    documents = load_documents()
    chunked_documents = chunk_documents(documents)
    save_chunked_documents(chunked_documents)
    print(f"Successfully chunked {len(documents)} documents into {len(chunked_documents)} chunks.")
