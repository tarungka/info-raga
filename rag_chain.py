import chromadb
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os

def get_bge_embeddings(model_name="BAAI/bge-base-en-v1.5", model_kwargs={'device': 'cpu'}, encode_kwargs={'normalize_embeddings': True}):
    """Initializes and returns BGE embeddings from HuggingFace."""
    return HuggingFaceBgeEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

def get_chroma_retriever(collection_name="rag_collection", embeddings=None):
    """Initializes and returns a Chroma vector store retriever."""
    client = chromadb.Client()
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings
    )
    return vectorstore.as_retriever()

def get_rag_chain(retriever):
    """Builds and returns a RAG chain."""
    template = """Answer the question based only on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    model = ChatGoogleGenerativeAI(model="gemini-1.0-pro")

    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )

if __name__ == "__main__":
    if "GOOGLE_API_KEY" not in os.environ:
        print("Please set the GOOGLE_API_KEY environment variable.")
    else:
        bge_embeddings = get_bge_embeddings()
        chroma_retriever = get_chroma_retriever(embeddings=bge_embeddings)
        rag_chain = get_rag_chain(chroma_retriever)
        response = rag_chain.invoke("What is the capital of France?")
        print(response)
