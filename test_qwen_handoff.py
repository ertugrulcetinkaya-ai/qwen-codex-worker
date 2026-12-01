"""Contract tests for the host-owned handoff lifecycle."""
import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import qwen_handoff as handoff


class HandoffTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.target = self.root / "project"
        self.target.mkdir()
        (self.target / "src").mkdir()
        (self.target / "tests").mkdir()
        (self.target / "src/code.py").write_text("value = 'local'\n")
        (self.target / "src/untracked.py").write_text("existing = True\n")
        (self.target / "tests/test_acceptance.py").write_text("# uncommitted acceptance\n")
        self.root_patch = mock.patch.object(handoff, "ROOT", self.root / "owned-jobs")
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.tmp.cleanup()

    def prepare(self):
        return handoff.prepare(str(self.target), "fix", ["src"], ["tests"],
                               ["src", "tests"], ["git status"], ["src", "tests"], [])

    async def test_local_changes_new_file_review_apply_and_repeat(self):
        prepared = self.prepare()
        job = handoff._job(prepared["handoff_id"])
        self.assertEqual((job / "base/src/code.py").read_text(), "value = 'local'\n")
        self.assertTrue((job / "base/src/untracked.py").exists())
        self.assertTrue((job / "base/tests/test_acceptance.py").exists())

        async def agent(**kwargs):
            work = Path(kwargs["sandbox"])
            (work / "src/code.py").write_text("value = 'fixed'\n")
            (work / "src/new.py").write_bytes(b"new = True\n")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True, "validation_commands": 1}

        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            result = await handoff.run(prepared["handoff_id"])
        self.assertEqual(result["state"], "ready")
        self.assertEqual(result["changed_paths"], ["src/code.py", "src/new.py"])
        patch = Path(result["patch_path"]).read_text()
        self.assertIn("-value = 'local'", patch)
        self.assertIn("+value = 'fixed'", patch)
        self.assertIn("new file mode", patch)
        self.assertEqual((self.target / "src/code.py").read_text(), "value = 'local'\n")
        with self.assertRaisesRegex(handoff.HandoffError, "digest"):
            handoff.apply(prepared["handoff_id"], "0" * 64)
        applied = handoff.apply(prepared["handoff_id"], result["patch_sha256"])
        self.assertEqual(applied["state"], "applied")
        self.assertEqual((self.target / "src/code.py").read_text(), "value = 'fixed'\n")
        self.assertTrue((self.target / "src/new.py").exists())
        self.assertTrue((self.target / "src/untracked.py").exists())
        with self.assertRaisesRegex(handoff.HandoffError, "already applied"):
            handoff.apply(prepared["handoff_id"], result["patch_sha256"])
        handoff.cleanup(prepared["handoff_id"])
        self.assertTrue((self.target / "src/new.py").exists())
        self.assertFalse(job.exists())

    async def test_target_conflict_keeps_user_edit_and_review_patch(self):
        prepared = self.prepare()
        async def agent(**kwargs):
            Path(kwargs["sandbox"], "src/code.py").write_text("value = 'fixed'\n")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            result = await handoff.run(prepared["handoff_id"])
        (self.target / "tests/test_acceptance.py").write_text("# user changed test\n")
        with self.assertRaisesRegex(handoff.HandoffError, "target changed"):
            handoff.apply(prepared["handoff_id"], result["patch_sha256"])
        self.assertEqual((self.target / "tests/test_acceptance.py").read_text(), "# user changed test\n")
        self.assertTrue(Path(result["patch_path"]).exists())
        self.assertEqual((self.target / "src/code.py").read_text(), "value = 'local'\n")

    async def test_interruption_then_resume_produces_complete_patch(self):
        prepared = self.prepare()
        job = handoff._job(prepared["handoff_id"])
        async def interrupted(**kwargs):
            Path(kwargs["sandbox"], "src/code.py").write_text("value = 'step one'\n")
            raise asyncio.CancelledError()
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=interrupted):
            with self.assertRaises(asyncio.CancelledError):
                await handoff.run(prepared["handoff_id"])
        self.assertEqual(json.loads((job / "manifest.json").read_text())["state"], "interrupted")
        async def resumed(**kwargs):
            self.assertTrue(kwargs["resume"])
            self.assertEqual(Path(kwargs["sandbox"], "src/code.py").read_text(), "value = 'step one'\n")
            Path(kwargs["sandbox"], "src/new.py").write_text("created = True\n")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=resumed):
            result = await handoff.run(prepared["handoff_id"], resume=True)
        patch = Path(result["patch_path"]).read_text()
        self.assertIn("-value = 'local'", patch)
        self.assertIn("+value = 'step one'", patch)
        self.assertIn("+created = True", patch)
        self.assertEqual(result["baseline_id"], prepared["baseline_id"])

    async def test_snapshot_rejects_sensitive_components_and_keeps_normal_names(self):
        protected = (".env.fixture", "ID_RSA.pub", "Id_Ed25519Local", "cert.PEM", "sign.KEY", "cert.P12", "cert.PFX", "cert.JKS", "sign.KEYSTORE", "KEY.PROPERTIES", ".NETRC", ".NPMRC", ".PYPIRC", ".SSH/config", ".AWS/config", ".GNUPG/config")
        for path in protected:
            with self.subTest(path=path):
                candidate = self.target / "src" / path
                candidate.parent.mkdir(parents=True, exist_ok=True)
                candidate.write_text("SYNTHETIC_PRIVATE_VALUE", encoding="utf-8")
                with self.assertRaisesRegex(handoff.HandoffError, "sensitive"):
                    self.prepare()
                candidate.unlink()
                if candidate.parent != self.target / "src":
                    candidate.parent.rmdir()
        for name in ("keyboard.dart", "monkey.py"):
            (self.target / "src" / name).write_text("ok")
        job = handoff._job(self.prepare()["handoff_id"])
        self.assertTrue((job / "base/src/keyboard.dart").is_file())
        self.assertTrue((job / "base/src/monkey.py").is_file())

    async def test_loopback_options_persist_and_legacy_manifest_stays_closed(self):
        arguments = (str(self.target), "fix", ["src"], ["tests"], ["src", "tests"],
                     ["git status"], ["src", "tests"], [])
        with mock.patch.dict("os.environ", {"QWEN_BASE_URL": "http://127.0.0.1:8000/v1"}):
            with self.assertRaisesRegex(handoff.HandoffError, "QWEN_BASE_URL port"):
                handoff.prepare(*arguments, validation_loopback=True,
                                validation_loopback_ports=[8000])
            prepared = handoff.prepare(*arguments, validation_loopback=True,
                                       validation_loopback_deny_ports=[9000])
        job_id = prepared["handoff_id"]
        manifest = handoff._job(job_id) / "manifest.json"
        with mock.patch.object(handoff, "run_qwen_agent_profile", new_callable=mock.AsyncMock) as agent:
            agent.return_value = {"status": "failed", "validated": False}
            await handoff.run(job_id)
            self.assertTrue(agent.await_args.kwargs["_validation_loopback"])
            self.assertEqual(agent.await_args.kwargs["_validation_loopback_deny_ports"], (9000,))
            legacy = json.loads(manifest.read_text())
            del legacy["validation_loopback_deny_ports"]
            manifest.write_text(json.dumps(legacy))
            await handoff.run(job_id, resume=True)
            self.assertFalse(agent.await_args.kwargs["_validation_loopback"])

    async def test_invalid_validation_empty_scope_and_symlink_are_rejected(self):
        with self.assertRaisesRegex(handoff.HandoffError, "validation command"):
            handoff.prepare(str(self.target), "fix", ["src"], [], ["src"], [], [], [])
        (self.target / "src/link").symlink_to(self.target / "tests")
        with self.assertRaisesRegex(handoff.HandoffError, "symlink"):
            self.prepare()
        with self.assertRaisesRegex(handoff.HandoffError, "invalid handoff id"):
            handoff.cleanup("../../project")
        self.assertTrue((self.target / "src/code.py").exists())

    async def test_missing_read_scope_and_empty_target_fail_before_copy(self):
        with self.assertRaisesRegex(handoff.HandoffError, "required scope does not exist"):
            handoff.prepare(str(self.target), "fix", ["src"], ["tests/missing.py"],
                            ["src", "tests"], ["git status"], [], [])
        with self.assertRaisesRegex(handoff.HandoffError, "target must be"):
            handoff.prepare("", "fix", ["src"], [], ["src"], ["git status"], [], [])

    async def test_unrepresentable_new_file_permissions_fail_before_application(self):
        prepared = self.prepare()
        async def agent(**kwargs):
            path = Path(kwargs["sandbox"], "src/private.py")
            path.write_text("new\n")
            path.chmod(0o600)
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            with self.assertRaisesRegex(handoff.HandoffError, "permissions"):
                await handoff.run(prepared["handoff_id"])
        self.assertFalse((self.target / "src/private.py").exists())

    async def test_existing_private_file_is_rejected_without_changing_target(self):
        path = self.target / "src/code.py"
        path.chmod(0o600)
        prepared = self.prepare()
        async def agent(**kwargs):
            Path(kwargs["sandbox"], "src/code.py").write_text("value = 'fixed'\n")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            with self.assertRaisesRegex(handoff.HandoffError, "permissions"):
                await handoff.run(prepared["handoff_id"])
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.read_text(), "value = 'local'\n")

    async def test_binary_and_no_newline_changes_have_complete_patch(self):
        (self.target / "src/binary.dat").write_bytes(b"\x00before\xff")
        (self.target / "src/plain.txt").write_bytes(b"no newline")
        prepared = self.prepare()
        async def agent(**kwargs):
            work = Path(kwargs["sandbox"])
            (work / "src/binary.dat").write_bytes(b"\x00after\xff")
            (work / "src/plain.txt").write_bytes(b"fixed")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            result = await handoff.run(prepared["handoff_id"])
        self.assertIn("GIT binary patch", Path(result["patch_path"]).read_text())
        self.assertIn("No newline at end of file", Path(result["patch_path"]).read_text())
        handoff.apply(prepared["handoff_id"], result["patch_sha256"])
        self.assertEqual((self.target / "src/binary.dat").read_bytes(), b"\x00after\xff")
        self.assertEqual((self.target / "src/plain.txt").read_bytes(), b"fixed")

    async def test_patch_preserves_header_like_content_and_non_utf8_bytes(self):
        (self.target / "src/text.txt").write_bytes(b"-- a/base/old\n\xff old\n")
        prepared = self.prepare()
        async def agent(**kwargs):
            Path(kwargs["sandbox"], "src/text.txt").write_bytes(b"-- a/base/new\n\xff new\n")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            result = await handoff.run(prepared["handoff_id"])
        patch = Path(result["patch_path"]).read_bytes()
        self.assertIn(b"--- a/base/old\n", patch)
        handoff.apply(prepared["handoff_id"], result["patch_sha256"])
        self.assertEqual((self.target / "src/text.txt").read_bytes(), b"-- a/base/new\n\xff new\n")

    async def test_failed_validation_never_produces_review_patch(self):
        prepared = self.prepare()
        async def agent(**kwargs):
            Path(kwargs["sandbox"], "src/code.py").write_text("value = 'unfinished'\n")
            return {"status": "timed_out", "validated": False}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            result = await handoff.run(prepared["handoff_id"])
        self.assertEqual(result["state"], "interrupted")
        self.assertFalse((handoff._job(prepared["handoff_id"]) / "review.patch").exists())
        with self.assertRaisesRegex(handoff.HandoffError, "not ready"):
            handoff.apply(prepared["handoff_id"], "0" * 64)

    async def test_new_user_file_after_review_blocks_apply(self):
        prepared = self.prepare()
        async def agent(**kwargs):
            Path(kwargs["sandbox"], "src/code.py").write_text("value = 'fixed'\n")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            result = await handoff.run(prepared["handoff_id"])
        (self.target / "src/user_new.py").write_text("user data\n")
        with self.assertRaisesRegex(handoff.HandoffError, "target changed"):
            handoff.apply(prepared["handoff_id"], result["patch_sha256"])
        self.assertEqual((self.target / "src/user_new.py").read_text(), "user data\n")
        self.assertTrue(Path(result["patch_path"]).exists())

    async def test_head_change_blocks_apply_and_preserves_patch(self):
        with mock.patch.object(handoff, "_head", return_value="original-head"):
            prepared = self.prepare()
        async def agent(**kwargs):
            Path(kwargs["sandbox"], "src/code.py").write_text("value = 'fixed'\n")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            result = await handoff.run(prepared["handoff_id"])
        with mock.patch.object(handoff, "_head", return_value="new-head"):
            with self.assertRaisesRegex(handoff.HandoffError, "target changed"):
                handoff.apply(prepared["handoff_id"], result["patch_sha256"])
        self.assertEqual((self.target / "src/code.py").read_text(), "value = 'local'\n")
        self.assertTrue(Path(result["patch_path"]).exists())

    async def test_missing_validation_output_is_created_only_in_host_copy(self):
        prepared = handoff.prepare(str(self.target), "fix", ["src"], ["tests"],
            ["src", "tests", "build"], ["git status"], ["src", "tests"], ["build"])
        job = handoff._job(prepared["handoff_id"])
        self.assertTrue((job / "work/build").is_dir())
        self.assertFalse((self.target / "build").exists())
        handoff.cleanup(prepared["handoff_id"])

    async def test_apply_in_git_subdirectory_changes_the_target(self):
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        prepared = self.prepare()
        async def agent(**kwargs):
            Path(kwargs["sandbox"], "src/code.py").write_text("value = 'fixed'\n")
            Path(kwargs["sandbox"], "src/nested_new.py").write_text("created = True\n")
            kwargs["_on_validated"]()
            return {"status": "validated", "validated": True}
        with mock.patch.object(handoff, "run_qwen_agent_profile", new=agent):
            result = await handoff.run(prepared["handoff_id"])
        handoff.apply(prepared["handoff_id"], result["patch_sha256"])
        self.assertEqual((self.target / "src/code.py").read_text(), "value = 'fixed'\n")
        self.assertEqual((self.target / "src/nested_new.py").read_text(), "created = True\n")

    async def test_cli_prepare_and_cleanup_use_shared_implementation(self):
        cli = Path(__file__).with_name("qwen_handoff_cli.py")
        request = {"action": "prepare", "target": str(self.target), "task": "fixture",
                   "write_paths": ["src"], "read_only": ["tests"],
                   "snapshot_paths": ["src", "tests"], "validation_commands": ["git status"],
                   "validation_read_paths": ["src", "tests"], "validation_output_paths": []}
        result = subprocess.run([sys.executable, str(cli)], input=json.dumps(request),
                                capture_output=True, text=True, check=True)
        job_id = json.loads(result.stdout)["handoff_id"]
        try:
            self.assertEqual(len(job_id), 32)
        finally:
            result = subprocess.run([sys.executable, str(cli)],
                                    input=json.dumps({"action": "cleanup", "job_id": job_id}),
                                    capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["state"], "cleaned")
