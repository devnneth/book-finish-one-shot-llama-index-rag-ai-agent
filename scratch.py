from llama_index.core.agent import ReActAgent
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import FunctionTool
import asyncio

def multiply(a: int, b: int) -> int:
    return a * b
tool = FunctionTool.from_defaults(fn=multiply)
llm = OpenAI(model="gpt-4o-mini")

agent = ReActAgent(tools=[tool], llm=llm, verbose=True)

async def main():
    res = await agent.run("What is 3 * 4?")
    print("FINAL:", res.response.content)

asyncio.run(main())
