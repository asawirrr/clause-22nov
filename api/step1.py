import asyncio
from langchain.mcp import MCPAdapter

SERVER = {"mcpServers": {"postgres": {
    "command": "uvx",
    # "args": ["postgres-mcp@0.3.0"],
    "args": ["--overrides", "fix.txt", "postgres-mcp@0.3.0"],
    "env": {"DATABASE_URI": "postgresql://postgres:password@localhost:5432/test"}
}}}


# async def main():
#     async with MCPAdapter(SERVER) as mcp:
#         for tool in await mcp.list_tools():
#             print(tool.name)

async def main():
    async with MCPAdapter(SERVER) as mcp:
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        result = await tools["execute_sql"].ainvoke({"sql": "SELECT version()"})
        # print(result)
        print(result[0]["text"])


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
