#!/usr/bin/env python3
"""Compare a stdio server's startup source fingerprint and schema to this checkout."""

import asyncio
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent
FILES = (
    "qwen_worker_server.py",
    "qwen_agent.py",
    "qwen_agent_profiles.py",
    "qwen_input_limits.py",
    "qwen_omlx_auth.py",
    "qwen_path_policy.py",
    "qwen_handoff.py",
    "qwen_task_budget.py",
)


async def inspect(command):
    params = StdioServerParameters(command=command[0], args=command[1:], cwd=ROOT)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            schemas = {tool.name: tool.inputSchema for tool in (await session.list_tools()).tools}
            resource = await session.read_resource("qwen://server/identity")
            identity = json.loads(resource.contents[0].text)
    return identity["source_sha256"], schemas


async def main():
    command = sys.argv[1:]
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        command = [sys.executable, str(ROOT / "qwen_worker_server.py")]
    expected = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", *FILES],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    actual, schemas = await inspect(command)
    reference_identity, reference_schemas = await inspect(
        [sys.executable, str(ROOT / "qwen_worker_server.py")]
    )
    result = {
        "checkout_head": head,
        "source_dirty": bool(dirty),
        "source_matches_checkout": actual == expected,
        "schema_matches_checkout": schemas == reference_schemas,
        "source_sha256": actual,
        "tools": schemas,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if (
        actual != expected
        or reference_identity != expected
        or schemas != reference_schemas
        or not {"qwen_agent", "qwen_patch", "qwen_agent_status", "qwen_handoff_prepare",
                "qwen_handoff_run", "qwen_handoff_apply", "qwen_handoff_cleanup"} <= schemas.keys()
        or "job_timeout_seconds" not in schemas.get("qwen_agent", {}).get("properties", {})
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
