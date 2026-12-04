import asyncio
from pathlib import Path

from langchain.mcp import MCPAdapter  # MCP client


async def main():
    async with MCPAdapter(Path("math_server.py")) as mcp:
        tools = await mcp.list_tools()

        for tool in tools:
            print(tool.name)


if __name__ == "__main__":
    asyncio.run(main())
