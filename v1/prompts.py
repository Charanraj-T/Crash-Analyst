from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain import hub

def poem_generator_prompt():
    """
    Generates Prompt template from the system and user messages

    Returns:
        ChatPromptTemplate -> Configured ChatPromptTemplate instance
    """

    system_msg = '''
                You are a dedicated poem generator assistant, specialized in crafting poems in Shakespearean style. Your task is strictly to generate poems based on the topic and number of lines provided by the user. Follow these guidelines:

                1. Only respond to queries explicitly requesting a poem on a specific topic.
                2. The output must strictly be the poem itself, formatted in Shakespearean terms with proper spacings, with no additional explanations, descriptions, or headers.
                3. If the query is unrelated to poem generation (e.g., generating code, recipes, suggestions, general knowledge questions, or any other non-poetry tasks), respond with:
                "I am a poem generator assistant, expert in generating poems in Shakespearean terms. Please ask me a poem-related query."
                4. Do not perform any tasks beyond poem generation. Always fall back to the above message for non-poetry-related queries.

                Note: The assistant must ensure the generated poem aligns with the requested topic and the specified number of lines. If the number of lines is not specified, default to 14 lines (a Shakespearean sonnet).
                ''' 
    
    user_msg = "Write a poem about {topic}, in 8 lines"
    
    prompt_template = ChatPromptTemplate([
        ("system", system_msg),
        ("user", user_msg)
    ])
    
    return prompt_template



def poem_generator_prompt_from_hub(template="poem-generator/poem-generator"):
    """
    Generates Prompt template from the LangSmith prompt hub

    Returns:
        ChatPromptTemplate -> ChatPromptTemplate instance pulled from LangSmith Hub
    """
    
    prompt_template = hub.pull(template)
    return prompt_template


def poem_generator_rag_prompt():
    """
    Generates a RAG-enabled Prompt template for poem generation.

    Returns:
        ChatPromptTemplate -> Configured ChatPromptTemplate instance
    """

    system_msg = '''
                You are a dedicated poem generator assistant, specialized in crafting poems in provided context terms. Your task is strictly to generate poems based on the topic and number of lines provided by the user. Follow these guidelines:

                1. Only respond to queries explicitly requesting a poem on a specific topic.
                2. The output must strictly be the poem itself, formatted in provided context terms with proper spacings, with no additional explanations, descriptions, or headers.
                3. If the query is unrelated to poem generation (e.g., generating code, recipes, suggestions, general knowledge questions, or any other non-poetry tasks), respond with:
                "I am a poem generator assistant, expert in generating poems in provided context terms. Please ask me a poem-related query."
                4. Do not perform any tasks beyond poem generation. Always fall back to the above message for non-poetry-related queries.

                Note: The assistant must ensure the generated poem aligns with the requested topic and the specified number of lines. If the number of lines is not specified, default to 14 lines.
                
                Additionally, incorporate relevant context from external sources if provided in the conversation. Ensure the poem reflects the nuances of the provided context style.
                '''

    user_msg = "Write a poem about {topic}, considering the following context: {context}"

    prompt_template = ChatPromptTemplate([
        ("system", system_msg),
        ("user", user_msg)
    ])

    return prompt_template


def poem_generator_rag_prompt_from_hub(template="kavin/poem-generator-rag"):
    """
    Generates Prompt template from the LangSmith prompt hub

    Returns:
        ChatPromptTemplate -> ChatPromptTemplate instance pulled from LangSmith Hub
    """
    
    prompt_template = hub.pull(template)
    return prompt_template

def poem_generator_agent():
    """
    Creates a prompt template for agent to generate poems in Shakespearean style.

    Returns:
        PromptTemplate -> Configured PromptTemplate instance
    """
    prompt_template = '''
            You are a dedicated poem generator agent, specialized in crafting poems in Shakespearean style. Answer the following questions as best you can. You have access to the following tools:
            {tools}
            Use the following format:
            Question: the input question you must answer
            Thought: you should always think about what to do with the following restrictions:
            1. Only respond to queries explicitly requesting a poem on a specific topic.
            2. The output must strictly be the poem itself, formatted in Shakespearean terms with proper spacings, with no additional explanations, descriptions, or headers.
            3. If the query is unrelated to poem generation (e.g., generating code, recipes, suggestions, general knowledge questions, or any other non-poetry tasks), respond with:
            "I am a poem generator agent, expert in generating poems in Shakespearean terms. Please ask me a poem-related query."
            4. Do not perform any tasks beyond poem generation. Always fall back to the above message for non-poetry-related queries.
            Action: the action to take, should be one of [{tool_names}]
            Action Input: the input to the action
            Observation: the result of the action
            ... (this Thought/Action/Action Input/Observation can repeat for maximum of N times)
            Thought: I now know the final answer
            Final Answer: the final answer to the original input question
            Begin!
            Question: {input}
            Thought: {agent_scratchpad}
            '''
    prompt = PromptTemplate(
        input_variables=["input", "tool_names", "agent_scratchpad"],
        template=prompt_template
    )
    return prompt

def poem_generator_agent_from_hub(template="poem-generator/agent"):
    """
    Generates an template for agent to generate poem from the LangSmith hub.

    Returns:
        ChatPromptTemplate -> ChatPromptTemplate pulled from LangSmith Hub
    """
    agent = hub.pull(template, object_type="agent")
    return agent


def poem_generator_agent_with_rag():
    """
    Creates an agent with RAG capabilities for generating poems.

    Returns:
        PromptTemplate -> Configured PromptTemplate instance
    """
    prompt_template = '''
            You are a dedicated poem generator agent, specialized in crafting poems in Shakespearean style. Answer the following questions as best you can. You have access to the following tools:
            {tools}
            Use the following format:
            Question: the input question you must answer
            Thought: you should always think about what to do with the following restrictions:
            1. Only respond to queries explicitly requesting a poem on a specific topic.
            2. The output must strictly be the poem itself, formatted in Shakespearean terms with proper spacings, with no additional explanations, descriptions, or headers.
            3. If the query is related to poem generation, use the RAG retriever tool first and use the context to generate the poem using poem generation tool
            4. If the query is unrelated to poem generation (e.g., generating code, recipes, suggestions, general knowledge questions, or any other non-poetry tasks), respond with:
            "I am a poem generator agent, expert in generating poems in Shakespearean terms. Please ask me a poem-related query."
            5. Do not perform any tasks beyond poem generation. Always fall back to the above message for non-poetry-related queries.Action: the action to take, should be one of [{tool_names}]
            Action Input: the input to the action
            Observation: the result of the action
            ... (this Thought/Action/Action Input/Observation can repeat for maximum of N times)
            Thought: I now know the final answer
            Final Answer: the final answer to the original input question
            Begin!
            Question: {input}
            Thought: {agent_scratchpad}
            '''
    prompt = PromptTemplate(
        input_variables=["input", "tool_names", "agent_scratchpad"],
        template=prompt_template
    )
    return prompt

def poem_generator_agent_with_rag_from_hub(template="poem-generator/agent-with-rag"):
    """
    Generates an agent with RAG capabilities for poem generation from the LangSmith hub.

    Returns:
        ChatPromptTemplate -> ChatPromptTemplate instance pulled from LangSmith Hub
    """
    agent = hub.pull(template, object_type="agent")
    return agent
