from langchain.agents import create_react_agent, AgentExecutor
import tools
import models
import prompts


#### AGENT ####
def generate_poem_with_agent(topic):
    """
    Generate a poem using a LangChain agent with a Shakespearean-style prompt.

    Args:
        topic(str) : Topic for the poem

    Returns:
        str: Generated poem.
    """
    # Define tools for the agent
    tools_list = [tools.poem_generator_tool()]

    # Initialize the agent with the Shakespearean-style prompt template
    prompt_template = prompts.poem_generator_agent()
    llm = models.create_chat_groq_model()
    agent = create_react_agent(tools=tools_list, llm=llm, prompt=prompt_template)
    agent_executor = AgentExecutor(agent=agent, tools=tools_list, handle_parsing_errors=True, verbose=True, stop_sequence=True, max_iterations=3)

    # Agent interaction
    response = agent_executor.invoke({"input":topic})
    return response

#### AGENT WITH RAG ####
def generate_poem_with_rag_agent(topic, vector):
    """
    Generate a poem using a LangChain agent with Retrieval-Augmented Generation (RAG).

    Args:
        topic (str): Topic for the poem
        vector (object): Instance of vector store

    Returns:
        str: Generated poem
    """
    # Define tools for the agent
    tools_list = [
        tools.rag_retriever_tool(vector),
        tools.poem_generator_tool()
    ]

    # Initialize the agent with the RAG-enabled prompt template
    prompt_template = prompts.poem_generator_agent_with_rag()
    llm = models.create_chat_groq_model()
    agent = create_react_agent(tools=tools_list, llm=llm, prompt=prompt_template)
    agent_executor = AgentExecutor(agent=agent, tools=tools_list, handle_parsing_errors=True, verbose=True, stop_sequence=True, max_iterations=3)

    # Agent interaction
    response = agent_executor.invoke({"input":topic})
    return response
