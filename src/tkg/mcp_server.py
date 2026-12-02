"""MCP server: the same tools the web chat uses, for an assistant such as Claude Desktop.

IMPORTANT: never use print() in this file. The server talks to the assistant through
standard output, so a stray print would break the connection.
"""
from mcp.server.fastmcp import FastMCP

from .tools import TOOLS
from .tracing import observe

mcp = FastMCP("temporal-knowledge-graph")

for _tool in TOOLS:
    mcp.add_tool(observe(name=f"mcp.{_tool['name']}")(_tool["fn"]),
                 name=_tool["name"], description=_tool["description"])


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
