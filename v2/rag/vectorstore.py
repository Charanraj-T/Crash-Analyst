from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import get_settings
from core import get_embeddings


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    settings = get_settings()
    return Chroma(
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
        collection_name="accident_analysis",
    )


def add_documents(documents: list[Document]) -> None:
    """Add documents to the vector store, batched under Chroma's max batch size."""
    store = get_vectorstore()
    batch_size = store._client.get_max_batch_size()
    for i in range(0, len(documents), batch_size):
        store.add_documents(documents[i : i + batch_size])


def delete_collection() -> None:
    get_vectorstore().delete_collection()
    get_vectorstore.cache_clear()


def count() -> int:
    """Number of records currently stored, so the UI can reflect state across restarts."""
    return get_vectorstore()._collection.count()
