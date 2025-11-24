import json
from faker import Faker
import random

def generate_evaluation_data(num_documents=50):
    """Generates a structured dataset for evaluation."""
    fake = Faker()
    data = []
    for _ in range(num_documents):
        company = fake.company()
        product = fake.word()
        fact = f"{company} is known for its innovative {product}."
        question = f"What is {company} known for?"
        answer = f"innovative {product}"
        data.append({"fact": fact, "question": question, "answer": answer})
    return data

def save_evaluation_data(data, filepath="evaluation_data.json"):
    """Saves the evaluation data to a JSON file."""
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

if __name__ == "__main__":
    evaluation_data = generate_evaluation_data()
    save_evaluation_data(evaluation_data)
    print(f"Generated and saved {len(evaluation_data)} evaluation documents to evaluation_data.json")
