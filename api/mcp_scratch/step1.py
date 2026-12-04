import asyncio

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain.messages import HumanMessage

from app.core.config import get_settings
from app.llm.models import get_chat_model

SERVER = {
    "mcpServers": {
        "postgres": {
            "command": "uvx",
            # "args": ["postgres-mcp@0.3.0"],
            "args": [
                "--overrides",
                "fix.txt",
                "postgres-mcp@0.3.0",
                "--access-mode=restricted",
            ],
            "env": {
                "DATABASE_URI": "postgresql://postgres:password@localhost:5432/test"
            },
        }
    }
}


# async def main():
#     async with MCPAdapter(SERVER) as mcp:
#         for tool in await mcp.list_tools():
#             print(tool.name)

# async def main():
#     async with MCPAdapter(SERVER) as mcp:
#         tools = {tool.name: tool for tool in await mcp.list_tools()}
#         result = await tools["execute_sql"].ainvoke({"sql": "SELECT version()"})
#         print(result)


async def main():
    async with MCPAdapter(SERVER) as mcp:
        postgres_mcp_tools = await mcp.list_tools()  # 9 tools
        agent = create_agent(
            model=get_chat_model(get_settings()),
            tools=postgres_mcp_tools,
            system_prompt="",
        )

        query = "Where is my order?"
        result = await agent.ainvoke({"messages": [HumanMessage(query)]})

        print(result["messages"][-1].text)

        # for message in result["messages"]:
        #     print(message.pretty_print())


if __name__ == "__main__":
    asyncio.run(main())


# 9 tools

# list_schemas
# list_objects
# get_object_details
# explain_query
# analyze_workload_indexes
# analyze_query_indexes
# analyze_db_health
# get_top_queries
# execute_sql
