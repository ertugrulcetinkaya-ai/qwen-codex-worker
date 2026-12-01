#!/usr/bin/env python3
"""JSON-stdin CLI for the same host handoff operations exposed over MCP."""
import asyncio
import inspect
import json
import sys
from typing import Any

import qwen_handoff
from qwen_input_limits import MAX_REQUEST_BYTES, read_bounded


async def _run(request):
    if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")
    request = dict(request)
    action = request.pop("action", None)
    operations: dict[str, Any] = {"prepare": qwen_handoff.prepare, "run": qwen_handoff.run,
                  "apply": qwen_handoff.apply, "cleanup": qwen_handoff.cleanup}
    if action not in operations:
        raise ValueError("unknown handoff action")
    operation = operations[action]
    inspect.signature(operation).bind(**request)
    if action == "run":
        return await operation(**request)
    return await asyncio.to_thread(operation, **request)


def main():
    try:
        raw = read_bounded(sys.stdin.buffer, MAX_REQUEST_BYTES, field="stdin")
        result = asyncio.run(_run(json.loads(raw.decode("utf-8"))))
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(f"handoff failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
