import chromadb
from langchain_chroma import Chroma
from utils import get_bge_embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from llm import CustomMockLLM
from langchain_community.retrievers import BM25Retriever
import os
import json
from langchain_core.documents import Document

def get_hybrid_retriever(embeddings, documents, bm25_retriever):
    """Creates a hybrid retriever that combines BM25 and Chroma."""

    client = chromadb.PersistentClient(path="chroma_db")
    vectorstore = Chroma(
        client=client,
        collection_name="rag_collection",
        embedding_function=embeddings
    )
    chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    # This is a manual workaround for hybrid search, implemented due to environment
    # issues preventing the use of LangChain's EnsembleRetriever. The ideal
    # solution is to replace this with `langchain.retrievers.EnsembleRetriever`.
    def get_combined_results(query):
        bm25_docs = bm25_retriever.invoke(query)
        chroma_docs = chroma_retriever.invoke(query)
        all_docs = bm25_docs + chroma_docs
        seen = set()
        unique_docs = []
        for doc in all_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                unique_docs.append(doc)

        # Simple manual reranking
        return [Document(page_content=doc.page_content) for doc in unique_docs[:5]]

    return get_combined_results

def get_rag_chain(retriever_fn):
    """Builds and returns a RAG chain and the llm."""
    template = """Answer the question based only on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    model = CustomMockLLM()

    chain = (
        {"context": retriever_fn, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )
    return chain, model

if __name__ == "__main__":
    with open("evaluation_data.json", "r") as f:
        data = json.load(f)
    documents = [item["fact"] for item in data]

    bge_embeddings = get_bge_embeddings()
    bm25_retriever = BM25Retriever.from_texts(documents, k=10)
    hybrid_retriever = get_hybrid_retriever(bge_embeddings, documents, bm25_retriever)

    rag_chain, llm = get_rag_chain(hybrid_retriever)

    response = rag_chain.invoke("What is Smith Inc known for?")
    print(response)
