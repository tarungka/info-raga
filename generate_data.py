import json
from faker import Faker

def generate_documents(num_documents=150):
    """Generates a list of documents with fake data."""
    fake = Faker()
    documents = []
    for _ in range(num_documents):
        documents.append(fake.paragraph(nb_sentences=10))
    return documents

def save_documents(documents, filepath="documents.json"):
    """Saves a list of documents to a JSON file."""
    with open(filepath, "w") as f:
        json.dump(documents, f, indent=2)

if __name__ == "__main__":
    documents = generate_documents()
    save_documents(documents)
    print(f"Generated and saved {len(documents)} documents to documents.json")
