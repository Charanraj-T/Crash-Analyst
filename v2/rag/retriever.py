from langchain.tools import Tool

from .vectorstore import VectorStoreManager


class RAGRetriever:

    def __init__(self):
        self.vectorstore = VectorStoreManager().get_vectorstore()

    def retrieve(self, query: str, k: int = 4) -> list[str]:
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        docs = retriever.get_relevant_documents(query)
        return [doc.page_content for doc in docs]

    def retrieve_formatted(self, query: str, k: int = 4) -> str:
        docs = self.retrieve(query, k)
        return "\n\n".join(docs)

    def as_tool(self) -> Tool:
        return Tool(
            name="RAG_Retriever",
            func=self.retrieve_formatted,
            description="Retrieves relevant documents from knowledge base for a given query"
        )
