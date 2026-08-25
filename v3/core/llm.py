import os
from functools import lru_cache

from langchain_groq import ChatGroq

from config import get_settings

os.environ["no_proxy"] = "*"


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    settings = get_settings()
    return ChatGroq(
        model=settings.groq_model,
        temperature=0.7,
        max_tokens=2048,
        max_retries=1,
        api_key=settings.groq_api_key,
    )
