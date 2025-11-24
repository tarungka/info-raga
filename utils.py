from langchain_community.embeddings import HuggingFaceBgeEmbeddings

def get_bge_embeddings(model_name="BAAI/bge-base-en-v1.5", model_kwargs={'device': 'cpu'}, encode_kwargs={'normalize_embeddings': True}):
    """Initializes and returns BGE embeddings from HuggingFace."""
    return HuggingFaceBgeEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
