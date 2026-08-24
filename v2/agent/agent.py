from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from config import get_settings
from core import get_llm
from rag import RAGRetriever
from .tools import aggregator_tool

SYSTEM_PROMPT = """You are an expert road safety analyst for a State Road Safety Authority.
Answer questions about road accidents thoroughly and accurately.

You have two tools over the uploaded accident data:
- RAG_Retriever: finds a handful of individual records similar to the question. Use it for
  lookups, e.g. "show me examples of..." or "what happened in this specific case".
- Accident_Data_Aggregator: computes exact counts, totals, top-N rankings, or grouped summaries
  over the ENTIRE dataset. Use it whenever the question needs a number or an overview across
  many records, e.g. "how many...", "top N...", "summarize/analyze all...".

Answer directly from your own knowledge only if neither tool is relevant."""

NO_TOOLS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("user", "{input}"),
])


class AccidentAnalysisAgent:
    """Road accident analysis agent with optional RAG retrieval and dataset aggregation."""

    def __init__(self, use_rag: bool = True):
        self.llm = get_llm()
        self.settings = get_settings()
        self.use_rag = use_rag

    def _build_tools(self) -> list:
        if not self.use_rag:
            return []
        tools = [RAGRetriever().as_tool()]
        agg = aggregator_tool()
        if agg:
            tools.append(agg)
        return tools

    def _run_with_tools(self, query: str, tools: list) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("user", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        agent = create_tool_calling_agent(llm=self.llm, tools=tools, prompt=prompt)
        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            max_iterations=self.settings.max_iterations,
            handle_parsing_errors=True,
        )
        return executor.invoke({"input": query}).get("output", "")

    def analyze(self, query: str) -> str:
        tools = self._build_tools()
        if not tools:
            return (NO_TOOLS_PROMPT | self.llm).invoke({"input": query}).content

        try:
            return self._run_with_tools(query, tools)
        except Exception:
            return (NO_TOOLS_PROMPT | self.llm).invoke({"input": query}).content
