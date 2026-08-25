from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings
load_dotenv()

class Settings(BaseSettings):
    """Configuration - only GROQ_API_KEY is required."""
    groq_api_key: str = Field(..., alias="GROQ_API_KEY")
    groq_model: str = "qwen/qwen3.6-27b"
    max_iterations: int = 5
    chroma_persist_dir: str = "./chroma_db"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    log_level: str = "INFO"
    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"

def get_settings() -> Settings:
    return Settings()
