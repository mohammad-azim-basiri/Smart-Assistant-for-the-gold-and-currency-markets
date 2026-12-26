from __future__ import annotations
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


logger = logging.getLogger(__name__)


class ZarvanMCPClient:
    """
    MCP Client for communicating with Zarvan Market MCP Server.
    """

    def __init__(
        self,
        server_command: str | None = None,
        server_args: list[str] | None = None,
    ):
        self.project_root = Path(__file__).resolve().parents[2]

        self.server_command = server_command or sys.executable
        self.server_args = server_args or [
            "-m",
            "src.mcp.server",
        ]

        self.exit_stack = AsyncExitStack()
        self.session: ClientSession | None = None
        self.connected = False

    async def connect(self) -> None:
        """
        Start MCP server and initialize client session.
        """

        if self.connected:
            return

        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH", "")

        env["PYTHONPATH"] = (
            str(self.project_root)
            + os.pathsep
            + existing_pythonpath
        )

        server_params = StdioServerParameters(
            command=self.server_command,
            args=self.server_args,
            env=env,
        )

        try:
            read_stream, write_stream = (
                await self.exit_stack.enter_async_context(
                    stdio_client(server_params)
                )
            )

            self.session = await self.exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )

            await self.session.initialize()

            self.connected = True
            logger.info("Connected to Zarvan MCP Server")

        except Exception:
            logger.exception("Failed to connect to MCP Server")
            await self.close()
            raise

    async def list_tools(self) -> list[dict[str, Any]]:
        """
        Return available MCP tools with input and output schemas.
        """

        self._ensure_connected()

        response = await self.session.list_tools()

        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
                "output_schema": tool.output_schema,
            }
            for tool in response.tools
        ]

    async def call_tool(self,tool_name: str,arguments: dict[str, Any] | None = None,) -> dict[str, Any]:

        self._ensure_connected()

        result = await self.session.call_tool(
            tool_name,
            arguments=arguments or {},
        )

        output = {
            "tool": tool_name,
            "is_error": result.is_error,
            "content": [],
            "structured_content": getattr(
                result,
                "structured_content",
                None,
            ),
        }

        for item in result.content:
            if hasattr(item, "text"):
                output["content"].append(item.text)
            else:
                output["content"].append(str(item))

        return output

    async def close(self) -> None:
        """
        Close MCP session and server process.
        """

        try:
            await self.exit_stack.aclose()

        finally:
            self.exit_stack = AsyncExitStack()
            self.session = None
            self.connected = False

            logger.info("MCP connection closed")

    def _ensure_connected(self) -> None:

        if not self.connected or self.session is None:
            raise RuntimeError(
                "MCP Client is not connected. Call connect() first."
            )

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.close()


async def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    async with ZarvanMCPClient() as client:

        # 1. Discover available tools
        print("\n========== AVAILABLE TOOLS ==========")

        tools = await client.list_tools()

        for tool in tools:

            print(f"\n========== {tool['name']} ==========")
            print(f"Description: {tool['description']}")

            print("\nInput Schema:")
            print(
                json.dumps(
                    tool["input_schema"],
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            )

            print("\nOutput Schema:")
            print(
                json.dumps(
                    tool["output_schema"],
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            )

        # 2. Check Rate Service health
        print("\n========== RATE SERVICE HEALTH ==========")

        health = await client.call_tool(
            "get_rate_service_health"
        )

        print(
            json.dumps(
                health,
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )

        # 3. Get latest gold quote
        print("\n========== LATEST GOLD QUOTE ==========")

        quote = await client.call_tool(
            "get_latest_quote",
            {
                "asset": "geram18",
                "market": "gold",
            },
        )

        print(
            json.dumps(
                quote,
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
