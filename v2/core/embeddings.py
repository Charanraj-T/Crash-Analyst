from langchain_huggingface import HuggingFaceEmbeddings

from config import get_settings


class EmbeddingFactory:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        settings = get_settings()
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model
        )

    def get_embeddings(self):
        return self.embeddings
