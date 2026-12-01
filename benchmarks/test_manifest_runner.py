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
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trial = root / "trial"
            trial.mkdir()
            results = root / "results"
            calls = []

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
                "--validation-loopback-deny-port", "9000",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run.subprocess, "check_output", return_value=task["revision"]),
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
            self.assertEqual(result["unexpected_project_changes"], [])
            diff = (output / "target.patch").read_text()
            for name in task["write_paths"]:
                self.assertIn(f"+++ b/{name}", diff)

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
