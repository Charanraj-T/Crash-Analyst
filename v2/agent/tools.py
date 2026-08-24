from typing import Callable

from langchain.tools import Tool


class PoemTools:

    @staticmethod
    def poem_generator_tool(generate_func: Callable) -> Tool:
        return Tool(
            name="Poem_Generator",
            func=generate_func,
            description="Generates creative poems based on a given topic"
        )
