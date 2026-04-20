import asyncio
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool

def add(a: int, b: int) -> int:
    return a + b

tools = [FunctionTool.from_defaults(fn=add)]
agent = ReActAgent(tools=tools, verbose=True)

async def main():
    result = await agent.run(user_msg="What is 2 + 2?")
    print(result.response.content)

asyncio.run(main())
