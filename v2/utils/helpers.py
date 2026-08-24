import logging

from config import get_settings


def format_documents(docs: list, separator: str = "\n\n") -> str:
    return separator.join(
        doc.page_content if hasattr(doc, 'page_content') else str(doc)
        for doc in docs
    )


def log_config() -> logging.Logger:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    return logging.getLogger(__name__)
