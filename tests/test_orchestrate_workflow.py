import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qwen_orchestrate import core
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
