import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class ManifestRunnerTests(unittest.TestCase):
    def test_virdim_passes_manifest_scopes_and_emits_patch_for_both_files(self):
        manifest = run.HERE / "virdim/turkish-search-tokens.json"
        task = run.load_task(manifest)
        acceptance = task["acceptance"]
        worker_head = "a" * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trial = root / "trial"
            trial.mkdir()
            results = root / "results"
            calls = []
            worker = root / "external-worker"
            (worker / ".venv/bin").mkdir(parents=True)
            (worker / ".venv/bin/python").touch()
            (worker / "qwen_worker_server.py").touch()

            def prepare(_upstream, _task, target, fixture, _call):
                destination = target / acceptance["target"]
                destination.parent.mkdir(parents=True)
                destination.write_bytes(fixture.read_bytes())
                for file in task["write_paths"]:
                    path = target / file
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("before\n")
                return ["lib", acceptance["target"]]

            def call(argv, target, _timeout):
                calls.append(argv)
                if len(calls) == 1:
                    return 1, 0, "\n".join(acceptance["baseline"]["markers"]), ""
                if len(calls) == 2:
                    prompt = argv[-1]
                    envelope = prompt.split("exactly ", 1)[1].split(", then", 1)[0]
                    request = json.loads(envelope)
                    self.assertEqual(_timeout, 1510)
                    self.assertIn("job_timeout_seconds 610", prompt)
                    self.assertIn("without retrying or taking over", prompt)
                    self.assertEqual(argv[argv.index("-m") + 1], "codex-fixture")
                    self.assertIn('mcp_servers.qwen_worker.env.QWEN_MODEL="worker-fixture"', argv)
                    self.assertIn("mcp_servers.qwen_worker.tool_timeout_sec=910", argv)
                    self.assertIn(
                        "mcp_servers.qwen_worker.command="
                        + json.dumps(str(worker.resolve() / ".venv/bin/python")), argv
                    )
                    self.assertIn(
                        "mcp_servers.qwen_worker.args="
                        + json.dumps([str(worker.resolve() / "qwen_worker_server.py")]), argv
                    )
                    self.assertEqual(
                        [arg for arg in argv if ".approval_mode=" in arg],
                        [f'mcp_servers.qwen_worker.tools.{tool}.approval_mode="approve"'
                         for tool in run.HANDOFF_TOOLS],
                    )
                    self.assertEqual(request["write_paths"], task["write_paths"])
                    self.assertEqual(
                        request["read_only"], task["read_paths"] + [acceptance["target"]]
                    )
                    self.assertIs(request["validation_loopback"], True)
                    self.assertEqual(request["validation_loopback_deny_ports"], [9000])
                    self.assertEqual(request["validation_commands"], [" ".join(acceptance["argv"])])
                    for name in task["write_paths"]:
                        (target / name).write_text("after\n")
                return 0, 0, "", ""

            argv = [
                "run.py", "--manifest", str(manifest), "--upstream-checkout", str(root),
                "--results", str(results), "--only", "codex-qwen",
                "--validation-loopback-deny-port", "9000", "--worker-checkout", str(worker),
                "--worker-model", "worker-fixture", "--codex-model", "codex-fixture",
                "--job-timeout-seconds", "610", "--mcp-tool-timeout-seconds", "910",
                "--client-timeout-seconds", "1510",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(
                    run.subprocess, "check_output", side_effect=[task["revision"], worker_head]
                ) as git,
                patch.object(run.tempfile, "mkdtemp", return_value=str(trial)),
                patch.object(run, "prepare_target", side_effect=prepare),
                patch.object(run, "call", side_effect=call),
                patch("builtins.print"),
            ):
                run.main()

            self.assertEqual([calls[0], calls[2]], [acceptance["argv"]] * 2)
            output = results / (task["id"] + "-codex-qwen")
            result = json.loads((output / "result.json").read_text())
            self.assertTrue(result["accepted"])
            self.assertEqual(result["model_requested"], "codex-fixture")
            self.assertEqual(result["worker_model_requested"], "worker-fixture")
            self.assertEqual(result["worker_checkout_head"], worker_head)
            git.assert_called_with(
                ["git", "-C", str(worker.resolve()), "rev-parse", "HEAD"], text=True
            )
            self.assertEqual(result["unexpected_project_changes"], [])
            diff = (output / "target.patch").read_text()
            for name in task["write_paths"]:
                self.assertIn(f"+++ b/{name}", diff)

    def test_client_commands_keep_direct_free_of_mcp_and_use_selected_models(self):
        worker = Path("/worker-checkout")
        direct = run.client_command(
            "codex", "direct", "selected-codex", worker, run.VIRDIM_WORKER_MODEL, 900, "prompt"
        )
        self.assertEqual(direct[direct.index("-m") + 1], "selected-codex")
        self.assertTrue(all("mcp_servers" not in arg for arg in direct))
        self.assertIn("--ignore-user-config", direct)
        claude = run.client_command(
            "claude", "qwen", "selected-claude", worker, run.VIRDIM_WORKER_MODEL, 900, "prompt"
        )
        self.assertEqual(claude[claude.index("--model") + 1], "selected-claude")
        server = json.loads(claude[claude.index("--mcp-config") + 1])["mcpServers"]["qwen_worker"]
        self.assertEqual(server["env"]["QWEN_MODEL"], "Qwen3.8-Flash-Next-oQ4e-mtp")

    def test_default_codex_model_reads_only_top_level_value(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            config = home / ".codex/config.toml"
            config.parent.mkdir()
            original = b'model = "default-codex"\n[profiles.example]\nmodel = "other"\n'
            config.write_bytes(original)
            with patch.object(run.Path, "home", return_value=home):
                self.assertEqual(run.default_codex_model(), "default-codex")
            self.assertEqual(config.read_bytes(), original)

    def test_codex_mcp_text_result_links_reported_worker_tokens(self):
        payload = {
            "handoff_id": "fixture",
            "validation": {"model": run.VIRDIM_WORKER_MODEL, "task_id": "task",
                           "prompt_tokens": 100, "completion_tokens": 20,
                           "model_calls": 1, "validated": True},
        }
        events = json.dumps({
            "type": "item.completed",
            "item": {"type": "mcp_tool_call", "tool": "qwen_handoff_run",
                     "result": {"structured_content": None,
                                "content": [{"type": "text", "text": json.dumps(payload)}]}},
        })
        metrics, = run.worker_usage(events)
        self.assertEqual(metrics["prompt_tokens"], 100)
        self.assertEqual(metrics["completion_tokens"], 20)
        self.assertTrue(metrics["validated"])

    def test_legacy_baseline_keeps_samples_command_and_failure_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = root / "prepared"
            source = prepared / run.TASK["writable"][0]
            source.parent.mkdir(parents=True)
            source.write_text("sample")
            (prepared / "test").mkdir()
            trial = root / "trial"
            trial.mkdir()
            results = root / "results"
            pins = {
                run.REPO / name: digest
                for name, digest in run.MANIFEST["worker_source_sha256"].items()
            }
            pins[source.resolve()] = run.TASK["source_sha256"]
            pins[run.HERE / run.TASK["test_fixture"]] = run.TASK["test_sha256"]
            argv = [
                "run.py", "--prepared-project", str(prepared), "--upstream-checkout", str(root),
                "--results", str(results), "--baseline-only",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run.subprocess, "check_output", return_value=run.MANIFEST["revision"]),
                patch.object(run.tempfile, "mkdtemp", return_value=str(trial)),
                patch.object(run, "sha", side_effect=pins.__getitem__),
                patch.object(run, "tree_sha", return_value=run.MANIFEST["prepared_project_sha256"]),
                patch.object(run, "call", return_value=(1, 0, "Actual: [7, 7]", "")) as call,
                patch("builtins.print"),
            ):
                run.main()

            call.assert_called_once_with(
                ["/bin/sh", "-c", run.MANIFEST["accept_command"]], trial / "project", 120
            )
            output = results / run.TASK["id"] / "baseline.log"
            self.assertEqual(output.read_text(), "Actual: [7, 7]")


if __name__ == "__main__":
    unittest.main()
