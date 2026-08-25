from langchain.agents import create_agent

from core import get_llm
from rag import vectorstore
from .tools import aggregator_tool, rag_retriever_tool

SYSTEM_PROMPT = """You are an expert road safety analyst for a State Road Safety Authority.
Answer questions about road accidents thoroughly and accurately.

You have two tools over the uploaded accident data:
- RAG_Retriever: finds a handful of individual records similar to the question. Use it for
  lookups, e.g. "show me examples of..." or "what happened in this specific case".
- Accident_Data_Aggregator: evaluates a pandas expression over the ENTIRE dataset for exact
  counts, totals, top-N rankings, or grouped summaries. Use it whenever the question needs a
  number or an overview across many records, e.g. "how many...", "top N...", "summarize...".

Answer directly from your own knowledge only if neither tool is relevant."""


class AccidentAnalysisAgent:
    """Road accident analysis agent with RAG retrieval and dataset aggregation."""

    def __init__(self):
        self.llm = get_llm()

    def analyze(self, query: str) -> str:
        tools = [rag_retriever_tool, aggregator_tool] if vectorstore.count() > 0 else []
        agent = create_agent(self.llm, tools=tools, system_prompt=SYSTEM_PROMPT)
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": query}]})
            return result["messages"][-1].content
        except Exception:
            # Cheap fallback, not a retry of the same path — avoids doubling cost on a glitch.
            return self.llm.invoke(query).content
