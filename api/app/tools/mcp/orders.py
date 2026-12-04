import sys

from langchain.mcp import MCPAdapter

from app.core.config import get_settings

settings = get_settings()

SERVER = {
    "mcpServers": {
        "orders": {
            "command": sys.executable,
            "env": {"CLAUSE_DATABASE_URI": settings.database_uri},
            "args": ["-m", "mcp_servers.orders_server"],
        }
    }
}


def orders_mcp() -> MCPAdapter:
    "Start the orders MCP Server and connect to it"
    return MCPAdapter(SERVER)


# if __name__ == "__main__":
#     import asyncio

#     async def check():
#         async with orders_mcp() as mcp:
#             tools = {tool.name: tool for tool in await mcp.list_tools()}
#             result = await tools["get_order"].ainvoke({"order_id": "Scom202611001"})
#             print(result)

#     asyncio.run(check())

# uv run python -m app.tools.mcp.orders
