from langchain_groq import ChatGroq

from config import get_settings


class LLMFactory:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        settings = get_settings()
        self.llm = ChatGroq(
            model="mixtral-8x7b-32768",
            temperature=0.7,
            max_tokens=2048,
            api_key=settings.groq_api_key
        )

    def get_llm(self):
        return self.llm
