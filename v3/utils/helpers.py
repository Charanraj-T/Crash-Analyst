import logging

from config import get_settings


def log_config() -> logging.Logger:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    logging.getLogger("streamlit.watcher.local_sources_watcher").setLevel(logging.ERROR)
    return logging.getLogger(__name__)
