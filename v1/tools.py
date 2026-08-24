from langchain.agents import Tool
import chains
from vectordb import retrieve_from_chroma

def poem_generator_tool():
    """
    Generate a tool that can create poems

    Args:
        topic - topic for the poem

    Returns:
        Poem generator Tool 
    """
    return Tool(
            name="Poem Generator",
            func=lambda topic: chains.generate_poem_chain(topic),
            description="Generates a poem based on a given topic.",
        )

def rag_retriever_tool(vector):
    """
    Create a Tool for retrieving relevant documents using RAG

    Args:
        vector (object): The vector store instance.

    Returns:
        Tool: A LangChain Tool object for RAG retrieval.
    """
    return Tool(
            name="RAG Retriever",
            func=lambda topic: "\n\n".join(
                doc.page_content for doc in retrieve_from_chroma(topic, vectorstore=vector)
            ),
            description="Retrieves relevant documents for a given topic using a vector store."
        )
