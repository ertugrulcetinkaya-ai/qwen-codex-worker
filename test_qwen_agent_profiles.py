"""Tests for qwen_agent_profiles adapter."""

import asyncio
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import qwen_agent_profiles as profiles


class TestNormalizeProfile(unittest.TestCase):
    def test_adapter_uses_real_agent_module(self):
        self.assertEqual(
            Path(profiles.qwen_agent.__file__).resolve(),
            Path(__file__).resolve().with_name("qwen_agent.py"),
        )
        self.assertTrue(hasattr(profiles.qwen_agent, "MAX_AGENT_HISTORY_CHARS"))

    def test_canonical_names(self):
        self.assertEqual(profiles.normalize_profile("non-thinking"), "non-thinking")
        self.assertEqual(profiles.normalize_profile("thinking"), "thinking")

    def test_aliases(self):
        self.assertEqual(profiles.normalize_profile("A"), "non-thinking")
        self.assertEqual(profiles.normalize_profile("a"), "non-thinking")
        self.assertEqual(profiles.normalize_profile("B"), "thinking")
        self.assertEqual(profiles.normalize_profile("b"), "thinking")

    def test_default(self):
        self.assertEqual(profiles.normalize_profile(None), "non-thinking")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            profiles.normalize_profile("unknown")
        with self.assertRaises(ValueError):
            profiles.normalize_profile(123)


class TestApplyProfilePayload(unittest.TestCase):
    def test_non_thinking_payload(self):
        req = {
            "model": "qwen",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
            "temperature": 0.1,
            "top_p": 0.5,
            "top_k": 5,
            "presence_penalty": 2.0,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        out = profiles.apply_profile_payload(req, "non-thinking")
        self.assertEqual(out["temperature"], 0.7)
        self.assertEqual(out["top_p"], 0.8)
        self.assertEqual(out["top_k"], 20)
        self.assertEqual(out["presence_penalty"], 1.5)
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(out["model"], "qwen")
        self.assertEqual(out["max_tokens"], 4096)
        self.assertEqual(out["messages"], req["messages"])

    def test_thinking_payload(self):
        req = {
            "model": "qwen",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
        }
        out = profiles.apply_profile_payload(req, "thinking")
        self.assertEqual(out["temperature"], 1.0)
        self.assertEqual(out["top_p"], 0.95)
        self.assertEqual(out["top_k"], 20)
        self.assertEqual(out["presence_penalty"], 0)
        self.assertEqual(
            out["chat_template_kwargs"],
            {
                "enable_thinking": True,
                "preserve_thinking": True,
                "reasoning_effort": "medium",
            },
        )
        self.assertEqual(out["max_tokens"], 4096)

    def test_preserves_extra_fields(self):
        req = {
            "model": "qwen",
            "messages": [],
            "custom_field": "keep_me",
            "max_tokens": 4096,
        }
        out = profiles.apply_profile_payload(req, "non-thinking")
        self.assertEqual(out["custom_field"], "keep_me")

    def test_does_not_mutate_original(self):
        req = {"model": "qwen", "messages": [], "temperature": 0.1}
        profiles.apply_profile_payload(req, "non-thinking")
        self.assertEqual(req["temperature"], 0.1)

    def test_default_profile(self):
        req = {"model": "qwen", "messages": []}
        out = profiles.apply_profile_payload(req)
        self.assertEqual(out["temperature"], 0.7)


class TestRunProfileRejectsUnknown(unittest.TestCase):
    def test_unknown_rejected_before_network(self):
        with patch.object(profiles.qwen_agent, "run_qwen_agent", new_callable=AsyncMock) as mock_run:
            with self.assertRaises(ValueError):
                asyncio.run(
                    profiles.run_qwen_agent_profile(profile="bogus")
                )
            mock_run.assert_not_called()


class TestRunProfileMetrics(unittest.TestCase):
    def _make_result(self, as_dict_value=None):
        result = MagicMock()
        result.as_dict.return_value = as_dict_value or {"output": "ok"}
        return result

    def test_basic_run_returns_profile_and_metrics(self):
        result = self._make_result()
        with patch.object(profiles.qwen_agent, "run_qwen_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = result
            out = asyncio.run(
                profiles.run_qwen_agent_profile(profile="non-thinking")
            )
        self.assertEqual(out["profile"], "non-thinking")
        self.assertIn("first_token_ms", out)
        self.assertIn("reasoning_tokens", out)
        self.assertIn("protocol_errors", out)
        self.assertEqual(out["output"], "ok")

    def test_reasoning_tokens_null_when_no_usage(self):
        result = self._make_result()
        with patch.object(profiles.qwen_agent, "run_qwen_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = result
            out = asyncio.run(
                profiles.run_qwen_agent_profile(profile="thinking")
            )
        self.assertIsNone(out["reasoning_tokens"])

    def test_agent_protocol_error_total_is_not_overwritten_by_parse_metric(self):
        result = self._make_result({"protocol_errors": 2})
        with patch.object(profiles.qwen_agent, "run_qwen_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = result
            out = asyncio.run(
                profiles.run_qwen_agent_profile(profile="non-thinking")
            )
        self.assertEqual(out["protocol_errors"], 2)
        self.assertEqual(out["response_parse_errors"], 0)

    def test_one_sandbox_cannot_mix_sampling_profiles(self):
        result = self._make_result()
        with tempfile.TemporaryDirectory() as directory:
            sandbox = Path(directory) / "sandbox"
            sandbox.mkdir()
            database = Path(directory) / "state" / "profiles.sqlite3"
            profiles._PROFILE_SANDBOX_BINDINGS.clear()
            with patch.object(profiles, "_PROFILE_BINDINGS_DB_PATH", database):
                with patch.object(
                    profiles.qwen_agent,
                    "run_qwen_agent",
                    new_callable=AsyncMock,
                ) as mock_run:
                    mock_run.return_value = result
                    asyncio.run(
                        profiles.run_qwen_agent_profile(
                            profile="non-thinking", sandbox=sandbox
                        )
                    )
                    with self.assertRaisesRegex(
                        ValueError, "clean, separate sandbox"
                    ):
                        asyncio.run(
                            profiles.run_qwen_agent_profile(
                                profile="thinking", sandbox=sandbox
                            )
                        )
                    mock_run.assert_awaited_once()
            profiles._PROFILE_SANDBOX_BINDINGS.clear()


class TestProfileSandboxIsolation(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        self.sandbox = self.directory / "sandbox"
        self.sandbox.mkdir()
        self.state_db = self.directory / "private-state" / "profiles.sqlite3"
        self.binding_path = patch.object(
            profiles, "_PROFILE_BINDINGS_DB_PATH", self.state_db
        )
        self.binding_path.start()
        profiles._PROFILE_SANDBOX_BINDINGS.clear()
        self.sentinel = self.sandbox / "sentinel.txt"
        self.sentinel.write_bytes(b"unchanged sentinel\n")

    def tearDown(self):
        profiles._PROFILE_SANDBOX_BINDINGS.clear()
        self.binding_path.stop()
        self.temporary_directory.cleanup()

    @staticmethod
    def _result():
        result = MagicMock()
        result.as_dict.return_value = {"validated": True}
        return result

    def _invoke(self, profile, runner=None, sandbox=None):
        if runner is None:
            runner = AsyncMock(return_value=self._result())
        with patch.object(profiles.qwen_agent, "run_qwen_agent", new=runner):
            return asyncio.run(
                profiles.run_qwen_agent_profile(
                    profile=profile,
                    sandbox=str(sandbox if sandbox is not None else self.sandbox),
                )
            )

    def test_concurrent_different_profiles_are_rejected(self):
        async def run_concurrent_calls():
            started = asyncio.Event()
            release = asyncio.Event()
            result = self._result()

            async def hold_first_call(**_kwargs):
                started.set()
                await release.wait()
                return result

            with patch.object(
                profiles.qwen_agent,
                "run_qwen_agent",
                new=hold_first_call,
            ):
                first = asyncio.create_task(
                    profiles.run_qwen_agent_profile(
                        profile="non-thinking", sandbox=str(self.sandbox)
                    )
                )
                await started.wait()
                with self.assertRaisesRegex(
                    ValueError, "clean, separate sandbox"
                ):
                    await profiles.run_qwen_agent_profile(
                        profile="thinking", sandbox=str(self.sandbox)
                    )
                release.set()
                await first

        asyncio.run(run_concurrent_calls())
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged sentinel\n")

    def test_failed_task_keeps_profile_binding_and_preserves_files(self):
        async def fail_run(**_kwargs):
            raise RuntimeError("expected test failure")

        with self.assertRaisesRegex(RuntimeError, "expected test failure"):
            self._invoke("non-thinking", runner=fail_run)
        next_run = AsyncMock(return_value=self._result())
        with self.assertRaisesRegex(ValueError, "clean, separate sandbox"):
            self._invoke("thinking", runner=next_run)
        next_run.assert_not_awaited()
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged sentinel\n")

    def test_reopened_sandbox_keeps_profile_binding_and_preserves_files(self):
        self._invoke("non-thinking")
        script = (
            "import sys; from pathlib import Path; "
            "import qwen_agent_profiles as p; "
            "p._PROFILE_BINDINGS_DB_PATH = Path(sys.argv[1]); "
            "p._claim_profile_sandbox('thinking', sys.argv[2])"
        )
        reopened = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(self.state_db),
                str(self.sandbox),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        self.assertNotEqual(reopened.returncode, 0)
        self.assertIn("already assigned to the non-thinking profile", reopened.stderr)
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged sentinel\n")

    def test_symlink_and_alternate_paths_share_the_binding(self):
        alias = self.directory / "alias"
        alias.symlink_to(self.sandbox, target_is_directory=True)
        self._invoke("non-thinking")
        next_run = AsyncMock(return_value=self._result())
        with self.assertRaisesRegex(ValueError, "clean, separate sandbox"):
            self._invoke("thinking", runner=next_run, sandbox=alias / ".")
        next_run.assert_not_awaited()
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged sentinel\n")

    def test_resume_keeps_bound_profile_and_rejects_a_change(self):
        self._invoke("non-thinking")
        runner = AsyncMock(return_value=self._result())
        with patch.object(profiles.qwen_agent, "run_qwen_agent", new=runner):
            asyncio.run(profiles.run_qwen_agent_profile(
                profile="non-thinking", sandbox=str(self.sandbox), resume=True
            ))
            self.assertTrue(runner.await_args.kwargs["resume"])
            self.assertEqual(runner.await_args.kwargs["profile"], "non-thinking")
            with self.assertRaisesRegex(ValueError, "clean, separate sandbox"):
                asyncio.run(profiles.run_qwen_agent_profile(
                    profile="thinking", sandbox=str(self.sandbox), resume=True
                ))
            runner.assert_awaited_once()


class TestProfileIsolation(unittest.TestCase):
    def test_profile_adapter_does_not_replace_agent_functions(self):
        original = profiles.qwen_agent.parse_action
        result = MagicMock()
        result.as_dict.return_value = {}
        with patch.object(profiles.qwen_agent, "run_qwen_agent", new=AsyncMock(return_value=result)) as runner:
            asyncio.run(profiles.run_qwen_agent_profile(profile="thinking"))
        self.assertIs(profiles.qwen_agent.parse_action, original)
        self.assertEqual(runner.await_args.kwargs["profile"], "thinking")


if __name__ == "__main__":
    unittest.main()
