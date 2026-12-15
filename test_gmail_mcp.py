
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PATH = (
    r"G:\Maktabsharif_AI\projects\Smart Assistant for the gold and currency markets"
    r"\external\Gmail-MCP-Server\dist\index.js"
)

async def main():

    # 1. Configure Gmail MCP server
    server = StdioServerParameters(
        command="node",
        args=[SERVER_PATH],
    )

    # 2. Connect to MCP server
    async with stdio_client(server) as (read, write):

        async with ClientSession(read, write) as session:

            # 3. Initialize connection
            await session.initialize()
            print("Connected to Gmail MCP!")

            # 4. Discover available tools
            tools = await session.list_tools()

            print("\nAvailable tools:")
            for tool in tools.tools:
                print("-", tool.name)

            # 5. Find draft_email tool
            draft_tool = next(
                (tool for tool in tools.tools
                 if tool.name == "draft_email"),
                None
            )

            if draft_tool is None:
                print("\nERROR: draft_email tool not found.")
                return

            print("\nDraft tool schema:")
            print(draft_tool.input_schema)

            # 6. Create a test draft
            print("\nCreating test draft...")

            result = await session.call_tool(
                "draft_email",
                {
                    "to": ["mye20057@gmail.com"],
                    "subject": "Zarvan AI - MCP Connection Test",
                    "body": (
                        "This is a test draft created "
                        "by Zarvan AI Gmail MCP."
                    )
                }
            )

            # 7. Display result
            print("\nDraft creation result:")
            print(result)

            if result.isError:
                print("\nDraft creation failed!")
            else:
                print("\nDraft tool call completed.")


if __name__ == "__main__":
    asyncio.run(main())
