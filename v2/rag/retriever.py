from langchain.tools import Tool

from .vectorstore import get_vectorstore


class RAGRetriever:

    def __init__(self, k: int = 4):
        self.vectorstore = get_vectorstore()
        self.k = k

    def retrieve(self, query: str) -> list[str]:
        docs = self.vectorstore.as_retriever(search_kwargs={"k": self.k}).invoke(query)
        return [doc.page_content for doc in docs]

    def retrieve_formatted(self, query: str) -> str:
        return "\n\n".join(self.retrieve(query))

    def as_tool(self) -> Tool:
        return Tool(
            name="RAG_Retriever",
            func=self.retrieve_formatted,
            description="Retrieves relevant accident records from the knowledge base for a given query",
        )
