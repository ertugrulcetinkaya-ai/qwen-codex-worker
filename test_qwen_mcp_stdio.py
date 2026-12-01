"""Exercise the checkout MCP server as a real stdio subprocess."""

import json
import os
import shlex
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import qwen_agent
import qwen_worker_server

ROOT = Path(__file__).resolve().parent


class _ModelHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "test-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = request.get("messages", [])
        handoff = any("HANDOFF_CONTROLLED_FIXTURE" in item.get("content", "") for item in messages)
        edited = any(item.get("role") == "assistant" for item in messages)
        if handoff and not edited:
            action = json.dumps({"action": "replace", "path": "source.txt", "old": "old", "new": "new"})
        else:
            action = json.dumps({"action": "done", "summary": "fixture complete"})
        event = {"choices": [{"delta": {"content": action}, "finish_reason": "stop"}]}
        body = ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@unittest.skipUnless(
    qwen_agent._command_sandbox_available(), "usable macOS command sandbox is unavailable"
)
class McpStdioValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_managed_resume_keeps_patch_from_original_baseline(self):
        import asyncio
        import base64

        from mcp.types import CancelledNotification, CancelledNotificationParams, ClientNotification

        second_request = threading.Event()
        release = threading.Event()

        class ResumeHandler(_ModelHandler):
            calls = 0
            guard = threading.Lock()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                with self.guard:
                    type(self).calls += 1
                    number = type(self).calls
                if number == 1:
                    action = {"action": "replace", "path": "a.txt", "old": "old", "new": "new"}
                elif number == 2:
                    second_request.set()
                    release.wait(timeout=10)
                    action = {"action": "done", "summary": "cancelled"}
                elif number == 3:
                    action = {"action": "replace", "path": "b.txt", "old": "old", "new": "new"}
                else:
                    action = {"action": "done", "summary": "complete"}
                event = {"choices": [{"delta": {"content": json.dumps(action)}, "finish_reason": "stop"}]}
                body = ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), ResumeHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="qwen-handoff-resume-") as directory:
                root = Path(directory)
                target = root / "target"
                target.mkdir()
                for name in ("a.txt", "b.txt"):
                    (target / name).write_text("old\n")
                settings = root / "settings.json"
                settings.write_text(json.dumps({"auth": {"api_key": "synthetic-test-key"}}))
                settings.chmod(0o600)
                env = dict(os.environ)
                env.update(QWEN_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                           QWEN_MODEL="test-model", QWEN_OMLX_SETTINGS_PATH=str(settings))
                bootstrap = ("import runpy,sys; from pathlib import Path; "
                             "import qwen_agent_profiles as p; p._PROFILE_BINDINGS_DB_PATH=Path(sys.argv[1]); "
                             "runpy.run_path(sys.argv[2], run_name='__main__')")
                params = StdioServerParameters(command=sys.executable,
                    args=["-c", bootstrap, str(root / "bindings.sqlite3"), str(ROOT / "qwen_worker_server.py")],
                    cwd=ROOT, env=env)
                code = "from pathlib import Path\nassert all(Path(p).read_text() == 'new\\n' for p in ('a.txt','b.txt'))"
                encoded = base64.b64encode(code.encode()).decode()
                program = f"import base64\nexec(base64.b64decode({encoded!r}))"
                command = f"{shlex.quote(sys.executable)} -c {shlex.quote(program)}"
                with tempfile.TemporaryFile(mode="w+") as diagnostics:
                    async with stdio_client(params, errlog=diagnostics) as (read, write):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            prepared = await session.call_tool("qwen_handoff_prepare", {
                                "target": str(target), "task": "resume fixture", "write_paths": ["a.txt", "b.txt"],
                                "read_only": [], "snapshot_paths": ["a.txt", "b.txt"],
                                "validation_commands": [command], "validation_read_paths": ["a.txt", "b.txt"],
                                "validation_output_paths": [],
                            })
                            self.assertFalse(prepared.isError, prepared)
                            job_id = prepared.structuredContent["handoff_id"]
                            try:
                                request_id = session._request_id
                                pending = asyncio.create_task(session.call_tool("qwen_handoff_run", {"handoff_id": job_id}))
                                self.assertTrue(await asyncio.to_thread(second_request.wait, 8))
                                await session.send_notification(ClientNotification(CancelledNotification(
                                    params=CancelledNotificationParams(requestId=request_id, reason="fixture"))))
                                try:
                                    await asyncio.wait_for(pending, 5)
                                except Exception:
                                    pass
                                release.set()
                                resumed = await session.call_tool("qwen_handoff_run", {"handoff_id": job_id, "resume": True})
                                self.assertFalse(resumed.isError, resumed)
                                data = resumed.structuredContent
                                self.assertEqual(data["state"], "ready")
                                self.assertEqual(data["baseline_id"], prepared.structuredContent["baseline_id"])
                                patch = Path(data["patch_path"]).read_text()
                                self.assertIn("a/a.txt", patch)
                                self.assertIn("a/b.txt", patch)
                                self.assertEqual(patch.count("-old"), 2)
                                self.assertEqual(patch.count("+new"), 2)
                                self.assertEqual((target / "a.txt").read_text(), "old\n")
                            finally:
                                release.set()
                                await session.call_tool("qwen_handoff_cleanup", {"handoff_id": job_id})
        finally:
            release.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    async def test_managed_handoff_over_stdio(self):
        import base64
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="qwen-handoff-mcp-") as directory:
                root = Path(directory)
                target = root / "target"
                target.mkdir()
                (target / "source.txt").write_text("old\n")
                settings = root / "settings.json"
                settings.write_text(json.dumps({"auth": {"api_key": "synthetic-test-key"}}))
                settings.chmod(0o600)
                env = dict(os.environ)
                env.update(QWEN_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                           QWEN_MODEL="test-model", QWEN_OMLX_SETTINGS_PATH=str(settings))
                bootstrap = ("import runpy,sys; from pathlib import Path; "
                             "import qwen_agent_profiles as p; p._PROFILE_BINDINGS_DB_PATH=Path(sys.argv[1]); "
                             "runpy.run_path(sys.argv[2], run_name='__main__')")
                params = StdioServerParameters(command=sys.executable,
                    args=["-c", bootstrap, str(root / "bindings.sqlite3"), str(ROOT / "qwen_worker_server.py")],
                    cwd=ROOT, env=env)
                code = "from pathlib import Path\nassert Path('source.txt').read_text() == 'new\\n'"
                encoded = base64.b64encode(code.encode()).decode()
                program = f"import base64\nexec(base64.b64decode({encoded!r}))"
                command = f"{shlex.quote(sys.executable)} -c {shlex.quote(program)}"
                with tempfile.TemporaryFile(mode="w+") as diagnostics:
                    async with stdio_client(params, errlog=diagnostics) as (read, write):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            prepared = await session.call_tool("qwen_handoff_prepare", {
                                "target": str(target), "task": "HANDOFF_CONTROLLED_FIXTURE",
                                "write_paths": ["source.txt"], "read_only": [],
                                "snapshot_paths": ["source.txt"], "validation_commands": [command],
                                "validation_read_paths": ["source.txt"], "validation_output_paths": [],
                            })
                            self.assertFalse(prepared.isError, prepared)
                            job_id = prepared.structuredContent["handoff_id"]
                            try:
                                result = await session.call_tool("qwen_handoff_run", {"handoff_id": job_id})
                                self.assertFalse(result.isError, result)
                                self.assertEqual(result.structuredContent["state"], "ready")
                                self.assertEqual((target / "source.txt").read_text(), "old\n")
                                applied = await session.call_tool("qwen_handoff_apply", {
                                    "handoff_id": job_id,
                                    "patch_sha256": result.structuredContent["patch_sha256"],
                                })
                                self.assertFalse(applied.isError, applied)
                                self.assertEqual((target / "source.txt").read_text(), "new\n")
                            finally:
                                await session.call_tool("qwen_handoff_cleanup", {"handoff_id": job_id})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    async def test_discovery_and_host_validation_success_and_failure(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="qwen-stdio-") as directory:
                root = Path(directory)
                settings = root / "settings.json"
                settings.write_text(json.dumps({"auth": {"api_key": "synthetic-test-key"}}))
                settings.chmod(0o600)
                env = dict(os.environ)
                env.update(
                    QWEN_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                    QWEN_MODEL="test-model",
                    QWEN_OMLX_SETTINGS_PATH=str(settings),
                )
                # Isolate profile bindings while running the actual checkout server entry point.
                bootstrap = (
                    "import runpy,sys; from pathlib import Path; "
                    "import qwen_agent_profiles as p; p._PROFILE_BINDINGS_DB_PATH=Path(sys.argv[1]); "
                    "runpy.run_path(sys.argv[2], run_name='__main__')"
                )
                params = StdioServerParameters(
                    command=sys.executable,
                    args=[
                        "-c",
                        bootstrap,
                        str(root / "bindings.sqlite3"),
                        str(ROOT / "qwen_worker_server.py"),
                    ],
                    cwd=ROOT,
                    env=env,
                )
                with tempfile.TemporaryFile(mode="w+") as diagnostics:
                    async with stdio_client(params, errlog=diagnostics) as (read, write):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            discovered = {
                                tool.name: tool for tool in (await session.list_tools()).tools
                            }
                            self.assertIn("qwen_patch", discovered)
                            self.assertIn("qwen_agent", discovered)
                            self.assertIn("qwen_agent_status", discovered)
                            identity = json.loads(
                                (await session.read_resource("qwen://server/identity"))
                                .contents[0]
                                .text
                            )
                            self.assertEqual(
                                identity["source_sha256"], qwen_worker_server._STARTUP_SOURCE_HASHES
                            )
                            properties = discovered["qwen_agent"].inputSchema["properties"]
                            self.assertIn("post_edit_commands", properties)
                            self.assertIn("task_id", properties)
                            self.assertIn("job_timeout_seconds", properties)
                            for passed in (True, False):
                                sandbox = root / ("pass" if passed else "fail")
                                sandbox.mkdir()
                                (sandbox / "test_fixture.py").write_text(
                                    "import unittest\nclass TestFixture(unittest.TestCase):\n"
                                    f"    def test_value(self): self.assertTrue({passed})\n"
                                )
                                command = (
                                    f"{shlex.quote(sys.executable)} -m unittest -q test_fixture"
                                )
                                result = await session.call_tool(
                                    "qwen_agent",
                                    {
                                        "task": "run fixture",
                                        "sandbox": str(sandbox),
                                        "allow": ["test_fixture.py"],
                                        "validation_commands": [command],
                                        "post_edit_commands": [],
                                        "max_actions": 1,
                                    },
                                )
                                if passed:
                                    self.assertFalse(result.isError, result)
                                    self.assertTrue(result.structuredContent["validated"])
                                    self.assertEqual(
                                        result.structuredContent["status"], "validated"
                                    )
                                else:
                                    self.assertFalse(result.isError, result)
                                    self.assertEqual(result.structuredContent["status"], "action_limit")
                                    self.assertFalse(result.structuredContent["validated"])
                    diagnostics.seek(0)
                    logs = diagnostics.read()
                    self.assertIn("stage=VALIDATION_COMMAND status=ok", logs)
                    self.assertIn("stage=VALIDATION_COMMAND status=error", logs)
                    self.assertIn("returncode=1", logs)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    async def test_concurrency_cancellation_timeout_and_reuse(self):
        import asyncio
        import base64
        import time

        from mcp.types import CancelledNotification, CancelledNotificationParams, ClientNotification

        server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="qwen-stdio-jobs-") as directory:
                root = Path(directory)
                sandbox = root / "sandbox"
                sandbox.mkdir()
                (sandbox / "source.txt").write_text("fixture")
                (sandbox / "output").mkdir()
                settings = root / "settings.json"
                settings.write_text(json.dumps({"auth": {"api_key": "synthetic-test-key"}}))
                settings.chmod(0o600)
                env = dict(os.environ)
                env.update(QWEN_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                           QWEN_MODEL="test-model", QWEN_OMLX_SETTINGS_PATH=str(settings))
                bootstrap = ("import runpy,sys; from pathlib import Path; "
                             "import qwen_agent_profiles as p; p._PROFILE_BINDINGS_DB_PATH=Path(sys.argv[1]); "
                             "runpy.run_path(sys.argv[2], run_name='__main__')")
                params = StdioServerParameters(command=sys.executable,
                    args=["-c", bootstrap, str(root / "bindings.sqlite3"), str(ROOT / "qwen_worker_server.py")],
                    cwd=ROOT, env=env)
                code = ("import os,pathlib,subprocess,sys,time\n"
                        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
                        "pathlib.Path('output/pids').write_text(str(os.getpid())+' '+str(child.pid))\n"
                        "time.sleep(60)\n")
                encoded = base64.b64encode(code.encode()).decode()
                program = f"import base64\nexec(base64.b64decode({encoded!r}))"
                command = f"{shlex.quote(sys.executable)} -c {shlex.quote(program)}"
                fast_command = f"{shlex.quote(sys.executable)} -c {shlex.quote('print(1)')}"
                args = {"task": "fixture", "sandbox": str(sandbox), "allow": ["source.txt"],
                        "validation_commands": [command], "validation_output_paths": ["output"],
                        "post_edit_commands": [], "max_actions": 1, "job_timeout_seconds": 20}

                async def wait_pids():
                    path = sandbox / "output/pids"
                    for _ in range(150):
                        if path.exists():
                            return [int(value) for value in path.read_text().split()]
                        await asyncio.sleep(0.05)
                    self.fail("validation process did not start")

                async def assert_exited(pids):
                    for _ in range(100):
                        alive = []
                        for pid in pids:
                            try:
                                os.kill(pid, 0)
                                alive.append(pid)
                            except ProcessLookupError:
                                pass
                        if not alive:
                            return
                        await asyncio.sleep(0.05)
                    self.fail(f"processes still present: {alive}")

                with tempfile.TemporaryFile(mode="w+") as diagnostics:
                    async with stdio_client(params, errlog=diagnostics) as (read1, write1):
                        async with ClientSession(read1, write1) as first:
                            await first.initialize()
                            async with stdio_client(params, errlog=diagnostics) as (read2, write2):
                                async with ClientSession(read2, write2) as second:
                                    await second.initialize()
                                    request_id = first._request_id
                                    running = asyncio.create_task(first.call_tool("qwen_agent", args))
                                    pids = await wait_pids()
                                    started = time.monotonic()
                                    await asyncio.wait_for(first.send_ping(), 2)
                                    self.assertLess(time.monotonic() - started, 2)
                                    status = await first.call_tool("qwen_agent_status", {"sandbox": str(sandbox)})
                                    self.assertEqual(status.structuredContent["status"], "running")
                                    self.assertTrue(status.structuredContent["task_id"])
                                    self.assertEqual(status.structuredContent["last_stage"], "VALIDATOR_PREFLIGHT")
                                    competing = await asyncio.wait_for(second.call_tool("qwen_agent", args), 3)
                                    self.assertTrue(competing.isError)
                                    self.assertIn("sandbox is already in use", str(competing.content))
                                    await first.send_notification(ClientNotification(CancelledNotification(
                                        params=CancelledNotificationParams(requestId=request_id, reason="test"))))
                                    async with asyncio.timeout(5):
                                        while True:
                                            status = await first.call_tool("qwen_agent_status", {"sandbox": str(sandbox)})
                                            if status.structuredContent["status"] == "cancelled":
                                                break
                                            await asyncio.sleep(0.05)
                                    try:
                                        await asyncio.wait_for(running, 5)
                                    except Exception:
                                        pass
                                    await assert_exited(pids)
                                    status = await first.call_tool("qwen_agent_status", {"sandbox": str(sandbox)})
                                    self.assertTrue(status.structuredContent["resumable"])
                                    (sandbox / "output/pids").unlink()
                                    timeout_result = await asyncio.wait_for(first.call_tool("qwen_agent", {
                                        **args, "job_timeout_seconds": 2.0,
                                    }), 8)
                                    self.assertFalse(timeout_result.isError, timeout_result)
                                    self.assertEqual(timeout_result.structuredContent["status"], "timed_out")
                                    self.assertTrue(timeout_result.structuredContent["task_id"])
                                    self.assertTrue(timeout_result.structuredContent["resumable"])
                                    self.assertIn(timeout_result.structuredContent["last_stage"],
                                                  {"VALIDATOR_PREFLIGHT", "VALIDATION_COMMAND"})
                                    timeout_status = await first.call_tool("qwen_agent_status", {"sandbox": str(sandbox)})
                                    self.assertEqual(timeout_status.structuredContent["task_id"], timeout_result.structuredContent["task_id"])
                                    self.assertEqual(timeout_status.structuredContent["status"], "timed_out")
                                    timeout_pids = await wait_pids()
                                    await assert_exited(timeout_pids)
                                    resumed = await asyncio.wait_for(second.call_tool("qwen_agent", {
                                        **args, "validation_commands": [fast_command], "resume": True,
                                    }), 8)
                                    self.assertFalse(resumed.isError, resumed)
                                    self.assertTrue(resumed.structuredContent["validated"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
