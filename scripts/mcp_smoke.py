# ============================================================
# mcp_smoke.py - quick test of ALL 3 MCP servers
# Acts like an AI agent: starts each server (locked to 31 Dec 2017),
# shows its tools, calls one tool, and prints the answer.
# ============================================================
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

AS_OF = "20171231"   # the time lock: pretend today is 31 Dec 2017

# For each server: which tool to call, and with what inputs
TESTS = {
    "faers": ("faers_2x2",
              {"drug": "ciprofloxacin", "event_terms": ["aortic aneurysm"], "as_of": "20220101"}),  # asks for the FUTURE on purpose
    "labels": ("label_on_date",
               {"drug": "ciprofloxacin", "event_terms": ["aortic aneurysm", "tendon rupture"]}),
    "literature": ("literature_search",
                   {"drug": "fluoroquinolone", "event_terms": ["aortic aneurysm"], "limit": 3}),
}


async def test_one(server_name, tool_name, inputs):
    # How to start this server: my Python, our file, this server name, + the date lock
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "dsi.mcp_servers", server_name],
        env={**os.environ, "DSI_AS_OF": AS_OF},
    )
    async with stdio_client(params) as (read, write):          # start the server
        async with ClientSession(read, write) as session:      # connect as the "customer"
            await session.initialize()                         # say hello
            tools = await session.list_tools()                 # ask for the menu
            print(f"\n===== {server_name} server =====")
            print("Tools on the menu:", [t.name for t in tools.tools])
            result = await session.call_tool(tool_name, inputs)   # order one tool
            answer = json.loads(result.content[0].text)           # text -> dictionary
            print(json.dumps(answer, indent=2)[:1500])            # print (first 1500 characters)


async def main():
    for server_name, (tool_name, inputs) in TESTS.items():     # test each server in turn
        await test_one(server_name, tool_name, inputs)


if __name__ == "__main__":
    asyncio.run(main())