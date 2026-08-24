from __future__ import annotations

from langchain.tools import Tool
from langchain_experimental.agents import create_pandas_dataframe_agent

from core import get_llm
from rag import dataframe_store


def aggregator_tool() -> Tool | None:
    """Tool for exact counts/top-N/summaries over the full ingested dataset, or None if nothing's ingested."""
    df = dataframe_store.load()
    if df is None:
        return None

    pandas_agent = create_pandas_dataframe_agent(
        get_llm(), df, agent_type="tool-calling", allow_dangerous_code=True
    )

    def run(query: str) -> str:
        return pandas_agent.invoke({"input": query})["output"]

    return Tool(
        name="Accident_Data_Aggregator",
        func=run,
        description=(
            "Computes exact counts, totals, top-N rankings, or grouped summaries over the FULL "
            "accident dataset (e.g. 'how many accidents in 2022', 'top 50 by severity', "
            "'summarize accidents by state'). Use this instead of RAG_Retriever whenever the "
            "question needs a number or an overview across many/all records rather than a "
            "handful of similar example rows."
        ),
    )
