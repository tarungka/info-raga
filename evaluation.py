from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from rag_chain import get_rag_chain, get_hybrid_retriever
from utils import get_bge_embeddings
import pandas as pd
import json
from langchain_community.retrievers import BM25Retriever

def create_evaluation_dataset():
    """Creates a golden dataset for evaluation."""
    with open("evaluation_data.json", "r") as f:
        data = json.load(f)
    questions = [item["question"] for item in data]
    ground_truths = [item["answer"] for item in data]
    return Dataset.from_dict({
        "question": questions,
        "ground_truth": ground_truths
    })

def prepare_for_evaluation(dataset, rag_chain, retriever_fn):
    """Generates the retrieved_contexts and response columns for the dataset."""
    questions = dataset["question"]
    responses = [rag_chain.invoke(q) for q in questions]
    retrieved_contexts = [[doc.page_content for doc in retriever_fn(q)] for q in questions]

    return dataset.add_column("response", responses).add_column("retrieved_contexts", retrieved_contexts)

def run_evaluation(dataset, llm):
    """Runs the Ragas evaluation and prints the results."""
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=llm,
        embeddings=get_bge_embeddings(),
        raise_exceptions=False,
    )
    df = result.to_pandas()
    print(df.to_string())

if __name__ == "__main__":
    bge_embeddings = get_bge_embeddings()
    with open("evaluation_data.json", "r") as f:
        data = json.load(f)
    documents = [item["fact"] for item in data]

    bm25_retriever = BM25Retriever.from_texts(documents, k=10)
    hybrid_retriever = get_hybrid_retriever(bge_embeddings, documents, bm25_retriever)
    rag_chain, llm = get_rag_chain(hybrid_retriever)
    evaluation_dataset = create_evaluation_dataset()
    evaluation_dataset = prepare_for_evaluation(evaluation_dataset, rag_chain, hybrid_retriever)
    run_evaluation(evaluation_dataset, llm)
