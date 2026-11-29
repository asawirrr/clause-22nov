import sys
from pathlib import Path
from langchain.mcp import MCPAdapter

from app.core.config import get_settings


ORDERS_MCP_SERVER_DIR = Path(__file__).resolve().parents[3] / "mcp_servers" / "orders_server.py"

settings = get_settings()

SERVER = {"mcpServers": {"orders": {
    "command": sys.executable,
    "args": [str(ORDERS_MCP_SERVER_DIR)],
    "env": {"DATABASE_URI": settings.database_uri}
}}}

def orders_mcp() -> MCPAdapter:
    "Start the orders MCP Server and connect to it"
    return MCPAdapter(SERVER)


if __name__ == "__main__":
    pass
