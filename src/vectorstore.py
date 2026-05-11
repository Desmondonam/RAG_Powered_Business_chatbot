import chromadb
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma  # type: ignore

from src.data_loader import load_all_documents


def build_vectorstore(api_key: str) -> Chroma:
    # Local embeddings — no API quota, no cost, works offline
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    client = chromadb.EphemeralClient()
    docs = load_all_documents()

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        client=client,
        collection_name="insurance_kb",
    )
    return vectorstore
