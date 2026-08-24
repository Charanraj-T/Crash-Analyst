from typing import Optional

from langchain_chroma import Chroma

from config import get_settings
from core import EmbeddingFactory


class VectorStoreManager:
    _instance: Optional['VectorStoreManager'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        settings = get_settings()
        embeddings = EmbeddingFactory().get_embeddings()
        self.vectorstore = Chroma(
            embedding_function=embeddings,
            persist_directory=settings.chroma_persist_dir
        )

    def get_vectorstore(self):
        return self.vectorstore

    def add_documents(self, documents: list):
        self.vectorstore.add_documents(documents)
        self.vectorstore.persist()

    def delete_collection(self):
        self.vectorstore.delete_collection()
