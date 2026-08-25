import logging

import pandas as pd
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Converts accident data rows into embeddable documents."""

    @staticmethod
    def process_dataframe(df: pd.DataFrame, source: str = "upload") -> list[Document]:
        documents = [
            Document(
                page_content=" | ".join(f"{col}: {row[col]}" for col in df.columns),
                metadata={
                    "source": source,
                    "row_id": int(idx),
                    "accident_id": str(row.get("accident_id", idx)),
                },
            )
            for idx, row in df.iterrows()
        ]
        logger.info("Processed %d accident records from %s", len(documents), source)
        return documents
