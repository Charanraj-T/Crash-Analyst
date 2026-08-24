from langchain_core.prompts import ChatPromptTemplate, PromptTemplate


class PromptTemplates:

    @staticmethod
    def poem_generator() -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages([
            ("system", "You are a creative poet who writes beautiful poems. Keep poems concise yet impactful."),
            ("user", "Write a poem about: {topic}")
        ])

    @staticmethod
    def poem_generator_with_rag() -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages([
            ("system", "You are a creative poet. Use the provided context to inspire your poem."),
            ("user", "Context: {context}\n\nWrite a poem about: {topic}")
        ])

    @staticmethod
    def react_agent() -> PromptTemplate:
        return PromptTemplate.from_template("""Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:""")
