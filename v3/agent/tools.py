import pandas as pd
from langchain_core.tools import tool

from rag import dataframe_store, vectorstore

_SAFE_BUILTINS = {"len": len, "sum": sum, "min": min, "max": max, "round": round, "sorted": sorted, "abs": abs}


@tool("RAG_Retriever")
def rag_retriever_tool(query: str) -> str:
    """Find accident records similar to the query via semantic search.
    Use for lookups, e.g. "show me examples of..." or "what happened in this specific case"."""
    docs = vectorstore.get_vectorstore().as_retriever(search_kwargs={"k": 4}).invoke(query)
    return "\n\n".join(doc.page_content for doc in docs) or "No matching records found."


@tool("Accident_Data_Aggregator")
def aggregator_tool(expression: str) -> str:
    """Evaluate one pandas expression against the full ingested dataset (available as `df`,
    with `pd` also in scope) to compute exact counts, totals, top-N rankings, or grouped
    summaries — e.g. df['year'].eq(2022).sum() or df['state'].value_counts().head(3).
    Use whenever the question needs a number or an overview across many/all records."""
    df = dataframe_store.load()
    if df is None:
        return "No data has been ingested yet."
    try:
        result = eval(expression, {"__builtins__": _SAFE_BUILTINS}, {"df": df, "pd": pd})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"
