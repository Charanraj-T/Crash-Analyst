import logging

from config import get_settings


def log_config() -> logging.Logger:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    return logging.getLogger(__name__)
