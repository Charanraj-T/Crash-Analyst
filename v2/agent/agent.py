from langchain.agents import create_react_agent, AgentExecutor

from config import get_settings
from core import LLMFactory, PromptTemplates
from rag import RAGRetriever
from .tools import PoemTools


class PoemAgent:

    def __init__(self, use_rag: bool = False):
        self.llm = LLMFactory().get_llm()
        self.use_rag = use_rag
        self.settings = get_settings()
        self.rag_retriever = RAGRetriever() if use_rag else None

    def _build_tools(self, poem_generator: callable) -> list:
        tools = [PoemTools.poem_generator_tool(poem_generator)]
        if self.use_rag and self.rag_retriever:
            tools.append(self.rag_retriever.as_tool())
        return tools

    def generate(self, topic: str, poem_generator: callable) -> str:
        tools = self._build_tools(poem_generator)
        prompt = PromptTemplates.react_agent()

        agent = create_react_agent(
            llm=self.llm,
            tools=tools,
            prompt=prompt
        )

        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            max_iterations=self.settings.max_iterations,
            handle_parsing_errors=True,
            verbose=False
        )

        result = executor.invoke({"input": topic})
        return result.get("output", "")
