import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qwen_orchestrate import cli, core
from qwen_orchestrate.adapters import ADAPTERS
from qwen_orchestrate.cli import main


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args]).strip()


@pytest.fixture
def job_data(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "config", "user.name", "Fixture")
    (repo / "value.txt").write_text("old\n")
    (repo / "other.txt").write_text("old\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "baseline")
    home = tmp_path / "jobs"
    monkeypatch.setenv("QWEN_JOBS_HOME", str(home))
    assert main(["new-job", "--job", "pilot", "--project", "mock"]) == 0
    job = home / "pilot"
    config = {
        "adapter": "python-uv", "validation_loopback": False, "dependency_paths": [],
        "setup_commands": [], "allowed_validation_commands": [["true"], {"prefix": ["false"]}],
        "gh_repo": "example/repo",
    }
    core.atomic_json(home / "projects/mock.json", config)
    core.atomic_json(job / "job.json", {"project": "mock", "tasks": ["change"]})
    spec_file = job / "specs/change.json"
    spec = {
        "id": "change", "repo_path": str(repo), "base_ref": "main",
        "write_paths": ["value.txt"], "read_paths": [], "task": "Change the value.",
        "acceptance": {"command": ["true"]}, "pr_title": "Change the value",
    }
    core.atomic_json(spec_file, spec)
    job, cfg, specs = core.load_job(home, "pilot")
    monkeypatch.setattr(ADAPTERS["python-uv"], "setup", lambda *_: None)
    monkeypatch.setattr(ADAPTERS["python-uv"], "wrap", lambda cmd, cfg: cmd)
    out = job / "runs/change"
    out.mkdir()
    return repo, job, cfg, specs[0], out, spec_file, spec


def change_patch(repo, name):
    path = repo / name
    path.write_text("new\n")
    try:
        return git(repo, "diff", "--", name) + b"\n"
    finally:
        path.write_text("old\n")


def test_validation_requires_fields_and_allowlisted_commands(job_data):
    _, job, _, _, _, path, spec = job_data
    spec["acceptance"] = {"command": ["true", "extra"]}
    core.atomic_json(path, spec)
    with pytest.raises(ValueError, match="not allowed"):
        core.load_job(job.parent, job.name)
    spec["acceptance"] = {"command": ["false", "extra"]}
    core.atomic_json(path, spec)
    assert core.load_job(job.parent, job.name)[2]
    del spec["pr_title"]
    core.atomic_json(path, spec)
    with pytest.raises(ValueError, match="pr_title"):
        core.load_job(job.parent, job.name)


def test_outside_patch_fails_after_two_attempts(job_data):
    repo, job, cfg, spec, out, _, _ = job_data
    patch = change_patch(repo, "other.txt")
    calls = []

    def handoff(*args):
        calls.append(args)
        return patch

    result = core.run_task(job, spec, cfg, out, out / "run.log", handoff=handoff)
    assert result["status"] == "qwen_failed"
    assert result["fallback"] == "codex_or_claude_code"
    assert result["attempts"] == len(calls) == 2
    assert not (out / "patch.diff").exists()
    assert not list((job / "worktrees").iterdir())


def test_approval_and_apply_creates_new_branch_with_commit(job_data):
    repo, job, cfg, spec, out, _, _ = job_data
    patch = change_patch(repo, "value.txt")
    log = out / "run.log"
    recorded = core.run_task(job, spec, cfg, out, log, handoff=lambda *_: patch)
    assert recorded["status"] == "awaiting_review"
    core.atomic_json(out / "result.json", recorded)
    assert core.apply_task(job, spec, cfg, out, log)["apply_status"] == "not_approved"
    approval = out / "APPROVED"
    approval.write_text("badsha")
    assert core.apply_task(job, spec, cfg, out, log)["apply_status"] == "sha_mismatch"
    approval.write_text(hashlib.sha256(patch).hexdigest() + "\n")
    initial = git(repo, "rev-parse", "HEAD")

    def fake_publish(repo, target, spec, cfg, branch, sha, log):
        assert branch == "qwen/pilot/change"
        assert git(target, "rev-parse", "HEAD^") == initial
        assert git(target, "show", "HEAD:value.txt") == b"new"
        return "https://example.invalid/pull/1"

    applied = core.apply_task(job, spec, cfg, out, log, publisher=fake_publish)
    assert applied["pr_url"] == "https://example.invalid/pull/1"
    assert applied["acceptance_exit"] == 0
    assert git(repo, "rev-parse", "HEAD") == initial
    assert git(repo, "show", "qwen/pilot/change:value.txt") == b"new"
    assert not list((job / "worktrees").iterdir())


def test_cli_emits_one_json_line_for_failure(capsys):
    assert main(["status", "--job", "../invalid"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["ok"] is False


def test_start_detaches_without_waiting_for_baseline(job_data, monkeypatch):
    repo, job, _, _, _, path, spec = job_data
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "fixture"\nversion = "0.0.1"\nrequires-python = ">=3.11"\n'
    )
    subprocess.run(["uv", "lock", "--offline"], cwd=repo, check=True, capture_output=True)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Add test environment")
    baseline = ["python", "-c", "import time; time.sleep(3)"]
    spec["acceptance"]["command"] = baseline
    core.atomic_json(path, spec)
    cfg_path = job.parent / "projects/mock.json"
    cfg = core.load_json(cfg_path)
    cfg["allowed_validation_commands"] = [baseline]
    core.atomic_json(cfg_path, cfg)
    root = Path(__file__).resolve().parents[1]
    started = time.monotonic()
    call = subprocess.run(
        [sys.executable, "-m", "qwen_orchestrate", "start", "run",
         "--job", "pilot", "--dry-run"],
        cwd=root, capture_output=True, text=True, check=True, timeout=2.5,
    )
    assert time.monotonic() - started < 2.5
    assert json.loads(call.stdout)["pid"] > 0
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = core.load_json(job / "state.json")
        if state.get("tasks") and not state["running"]:
            assert state["tasks"]["change"]["run"] == "dry_run"
            break
        time.sleep(0.1)
    else:
        pytest.fail("background phase did not finish")


def test_run_does_not_execute_an_unreviewed_patch_on_the_host(job_data, tmp_path):
    repo, job, cfg, spec, out, _, _ = job_data
    marker = tmp_path / "marker"
    (repo / "check.sh").write_text("exit 0\n")
    git(repo, "add", "check.sh")
    git(repo, "commit", "-m", "add check")
    (repo / "check.sh").write_text(f"echo ran > {marker}\n")
    patch = git(repo, "diff", "--", "check.sh") + b"\n"
    git(repo, "checkout", "--", "check.sh")
    spec["write_paths"] = ["check.sh"]
    spec["acceptance"]["command"] = ("sh", "check.sh")
    result = core.run_task(job, spec, cfg, out, out / "run.log", handoff=lambda *_: patch)
    assert result["status"] == "awaiting_review"
    assert not marker.exists()


def test_failed_apply_can_be_started_again(job_data):
    repo, job, cfg, spec, out, _, _ = job_data
    patch = change_patch(repo, "value.txt")
    log = out / "run.log"
    core.atomic_json(
        out / "result.json", core.run_task(job, spec, cfg, out, log, handoff=lambda *_: patch),
    )
    (out / "APPROVED").write_text(hashlib.sha256(patch).hexdigest())
    spec["acceptance"]["command"] = ("false",)
    with pytest.raises(core.CommandFailed):
        core.apply_task(job, spec, cfg, out, log, publisher=lambda *_: "unused")
    assert not git(repo, "branch", "--list", "qwen/*")
    spec["acceptance"]["command"] = ("true",)
    applied = core.apply_task(job, spec, cfg, out, log, publisher=lambda *_: "https://pr")
    assert applied["apply_status"] == "applied"


def test_changed_spec_archives_the_old_patch_and_runs_again(job_data, monkeypatch):
    repo, job, _, _, out, path, raw = job_data
    patches = [change_patch(repo, "value.txt")]
    monkeypatch.setattr(cli, "preflight", lambda *_, **__: {})
    original = core.run_task
    monkeypatch.setattr(core, "run_task", lambda *args, **kwargs: original(
        *args, **kwargs, handoff=lambda *_: patches[-1]))
    options = argparse.Namespace(phase="run", dry_run=False)
    cli.run_batch(*core.load_job(job.parent, job.name), options)
    first = json.loads((out / "result.json").read_text())
    (out / "APPROVED").write_text(first["patch_sha256"])
    raw["task"] = "Change the value differently."
    core.atomic_json(path, raw)
    (repo / "value.txt").write_text("newer\n")
    patches.append(git(repo, "diff", "--", "value.txt") + b"\n")
    git(repo, "checkout", "--", "value.txt")
    cli.run_batch(*core.load_job(job.parent, job.name), options)
    second = json.loads((out / "result.json").read_text())
    assert second["patch_sha256"] != first["patch_sha256"]
    assert second["spec_sha256"] != first["spec_sha256"]
    assert not (out / "APPROVED").exists()
    archived = out / "superseded" / first["patch_sha256"][:12]
    assert (archived / "patch.diff").read_bytes() == patches[0]
    assert (archived / "APPROVED").exists()


def test_failed_attempt_logs_its_reason(job_data):
    _, job, cfg, spec, out, _, _ = job_data

    def handoff(*_):
        raise ValueError("snapshot is too large")

    core.run_task(job, spec, cfg, out, out / "run.log", handoff=handoff)
    assert "snapshot is too large" in (out / "run.log").read_text()
