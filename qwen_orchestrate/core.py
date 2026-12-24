"""Orchestrate individual run and apply tasks using isolated Git worktrees."""

import asyncio
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import qwen_handoff

from .adapters import ADAPTERS
from .spec import identifier, load_json, path_name, project_config, task_spec, within


class CommandFailed(ValueError):
    def __init__(self, args, code):
        self.code = code
        super().__init__(f"{args[0]} exited {code}; see the task log")


def atomic_json(path, value):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".state-")
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(value, out, ensure_ascii=False, indent=2)
            out.write("\n")
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def invoke(args, cwd, log, *, check=True, stdin=None, timeout=600):
    args = list(args)
    completed = subprocess.run(
        args, cwd=cwd, input=stdin, capture_output=True, timeout=timeout, check=False,
    )
    with log.open("ab") as stream:
        stream.write(completed.stdout)
        stream.write(completed.stderr)
    if check and completed.returncode:
        raise CommandFailed(args, completed.returncode)
    return completed


def load_job(home, name, selected=None):
    identifier(name, "job")
    job = home / name
    definition = load_json(job / "job.json")
    project = identifier(definition.get("project"), "project")
    cfg = project_config(home / "projects" / f"{project}.json")
    ids = definition.get("tasks")
    if not isinstance(ids, list) or not ids:
        raise ValueError("job.tasks must be a nonempty array")
    ids = [identifier(task, "task") for task in ids]
    if len(ids) != len(set(ids)):
        raise ValueError("job.tasks contains duplicate IDs")
    if selected is not None:
        ids = selected.split(",")
        if len(set(ids)) != len(ids) or not set(ids).issubset(definition["tasks"]):
            raise ValueError("--tasks must select distinct tasks from job.json")
    specs = []
    for task in ids:
        source = job / "specs" / f"{task}.json"
        spec = task_spec(source, cfg, task)
        digest = hashlib.sha256(source.read_bytes())
        test_file = spec["acceptance"].get("test_file")
        if isinstance(test_file, dict):
            fixture = (job / "specs" / test_file["source"]).resolve()
            if not fixture.is_relative_to(job / "specs") or not fixture.is_file():
                raise ValueError("acceptance fixture must be a regular file inside specs/")
            spec["fixture_bytes"] = fixture.read_bytes()
            digest.update(b"\0" + spec["fixture_bytes"])
        spec["spec_sha256"] = digest.hexdigest()
        specs.append(spec)
    return job, cfg, specs


def git(args, repo, log, **kwargs):
    return invoke(["git", *args], repo, log, **kwargs)


def repo_path(spec):
    return Path(spec["repo_path"]).expanduser().resolve()


def revision(spec, log):
    return git(["rev-parse", "--verify", spec["base_ref"] + "^{commit}"],
               repo_path(spec), log).stdout.decode().strip()


@contextmanager
def worktree(job, spec, phase, commit, log, branch=None):
    repo = repo_path(spec)
    target = job / "worktrees" / f"{phase}-{spec['id']}"
    args = ["-b", branch] if branch else ["--detach"]
    git(["worktree", "add", *args, str(target), commit], repo, log)
    try:
        yield target
    except BaseException:
        git(["worktree", "remove", "--force", str(target)], repo, log)
        if branch:
            # The reviewed patch stays in runs/, so a failed apply can start over.
            git(["branch", "-D", branch], repo, log)
        raise
    git(["worktree", "remove", "--force", str(target)], repo, log)


def archive_superseded(out, record):
    """Keep evidence for an old spec while making room for a new run."""
    if record.get("pr_url"):
        raise ValueError("task was already applied; add a new task for further changes")
    target = out / "superseded" / record["patch_sha256"][:12]
    target.mkdir(parents=True, exist_ok=True)
    for name in ("patch.diff", "patch.sha256", "result.json", "APPROVED"):
        if (out / name).exists():
            os.replace(out / name, target / name)


def setup(target, cfg, log):
    adapter = ADAPTERS[cfg["adapter"]]
    adapter.setup(target, cfg, lambda args, cwd: invoke(args, cwd, log))
    for cmd in cfg["setup_commands"]:
        invoke(cmd, target, log)
    return adapter.wrap


def stage_fixture(target, spec):
    fixture = spec["acceptance"].get("test_file")
    if isinstance(fixture, dict):
        path = target / fixture["target"]
        if not path.resolve().is_relative_to(target):
            raise ValueError("acceptance test destination leaves the worktree")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(spec["fixture_bytes"])
    elif fixture and not (target / fixture).is_file():
        raise ValueError("acceptance.test_file does not exist in the base revision")


def handoff_runner(target, spec, cfg, argv):
    adapter = ADAPTERS[cfg["adapter"]]
    read_only = list(spec["read_paths"])
    fixture = spec["acceptance"].get("test_file")
    if isinstance(fixture, dict):
        fixture = fixture["target"]
    if fixture and not within(fixture, read_only):
        read_only.append(fixture)
    validation_reads = list(dict.fromkeys([*read_only, *cfg["dependency_paths"], *adapter.generated]))
    snapshot = list(dict.fromkeys([*spec["write_paths"], *validation_reads]))
    prepared = qwen_handoff.prepare(
        str(target), spec["task"], spec["write_paths"], read_only, snapshot,
        [shlex.join(argv)], validation_reads, list(adapter.generated),
        validation_loopback=cfg["validation_loopback"],
    )
    job_id = prepared["handoff_id"]
    try:
        result = asyncio.run(qwen_handoff.run(job_id, max_actions=spec.get("max_actions", 25)))
        if result.get("state") != "ready" or result.get("validation", {}).get("validated") is not True:
            status = result.get("validation", {}).get("status", result.get("state"))
            raise ValueError(f"handoff did not validate: {status}")
        patch = Path(result["patch_path"]).read_bytes()
        if hashlib.sha256(patch).hexdigest() != result["patch_sha256"]:
            raise ValueError("handoff patch digest mismatch")
        return patch
    finally:
        qwen_handoff.cleanup(job_id)


def apply_index(patch, target, spec, log):
    # Inspect the actual index, including both sides of any rename.
    git(["apply", "--index", "-"], target, log, stdin=patch)
    names = git(["diff", "--cached", "--name-only", "--no-renames", "-z"], target, log)
    paths = [path_name(os.fsdecode(p)) for p in names.stdout.split(b"\0") if p]
    if not paths or any(not within(path, spec["write_paths"]) for path in paths):
        raise ValueError("patch changes files outside write_paths or is empty")
    return paths


def verify_index(target, paths, log):
    if git(["diff", "--quiet", "--", *paths], target, log, check=False).returncode:
        raise ValueError("setup or acceptance changed staged files")


def run_task(job, spec, cfg, out, log, *, dry_run=False, handoff=handoff_runner):
    commit = revision(spec, log)
    details = {"base_commit": commit, "spec_sha256": spec["spec_sha256"]}
    attempts = 1 if dry_run else 2
    for attempt in range(1, attempts + 1):
        with worktree(job, spec, "run", commit, log) as target:
            stage_fixture(target, spec)
            wrap = setup(target, cfg, log)
            argv = wrap(spec["acceptance"]["command"], cfg)
            baseline = invoke(argv, target, log, check=False)
            details.update(baseline_exit=baseline.returncode, attempts=attempt)
            if dry_run:
                return {"status": "dry_run", **details}
            try:
                patch = handoff(target, spec, cfg, argv)
                # The handoff already ran acceptance inside its sandbox. Do not execute an
                # unreviewed patch on the host; apply reruns acceptance after approval.
                apply_index(patch, target, spec, log)
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                with log.open("a") as stream:
                    stream.write(f"attempt {attempt}: {type(exc).__name__}: {exc}\n")
                continue
            sha = hashlib.sha256(patch).hexdigest()
            (out / "patch.diff").write_bytes(patch)
            (out / "patch.sha256").write_text(sha + "\n")
            return {"status": "awaiting_review", "patch_sha256": sha, **details}
    return {"status": "qwen_failed", "fallback": "codex_or_claude_code", **details}


def base_branch(spec):
    base = spec.get("base_branch", spec["base_ref"])
    for prefix in ("refs/remotes/origin/", "refs/heads/", "origin/"):
        base = base.removeprefix(prefix)
    if base.startswith("-") or all(c in "0123456789abcdef" for c in base):
        raise ValueError("apply requires a branch base; set base_branch for a pinned SHA")
    return base


def publish(repo, target, spec, cfg, branch, sha, log):
    git(["push", "origin", f"HEAD:refs/heads/{branch}"], target, log)
    body = (
        spec.get("pr_body", "") + f"\n\nSpec: {spec['id']}\nPatch SHA-256: {sha}"
        "\nValidation: independent acceptance command passed (exit 0).\n"
    )
    result = invoke([
        "gh", "pr", "create", "--draft", "--repo", cfg["gh_repo"],
        "--base", base_branch(spec), "--head", branch, "--title", spec["pr_title"],
        "--body-file", "-",
    ], repo, log, stdin=body.encode())
    return result.stdout.decode().strip().splitlines()[-1]


def apply_task(job, spec, cfg, out, log, *, publisher=publish):
    approval = out / "APPROVED"
    if not approval.is_file():
        return {"apply_status": "not_approved"}
    patch_file = out / "patch.diff"
    if not patch_file.is_file():
        return {"apply_status": "sha_mismatch"}
    patch = patch_file.read_bytes()
    sha = hashlib.sha256(patch).hexdigest()
    if approval.read_text().strip() != sha:
        return {"apply_status": "sha_mismatch"}
    record = load_json(out / "result.json")
    if record.get("patch_sha256") != sha or record.get("spec_sha256") != spec["spec_sha256"]:
        return {"apply_status": "sha_mismatch"}
    if record.get("pr_url"):
        return {"apply_status": "applied", "pr_url": record["pr_url"]}
    commit = record["base_commit"]
    repo = repo_path(spec)
    branch = spec.get("branch_name", f"qwen/{job.name}/{spec['id']}")
    base = base_branch(spec)
    if branch.startswith("-") or branch in {"main", "master", base}:
        raise ValueError("apply requires a new, non-base branch")
    git(["check-ref-format", "--branch", branch], repo, log)
    if publisher is publish:
        remote = git(["remote", "get-url", "--push", "origin"], repo, log).stdout.decode().strip()
        expected = cfg["gh_repo"]
        if remote.removesuffix(".git") not in {
            f"https://github.com/{expected}", f"git@github.com:{expected}",
            f"ssh://git@github.com/{expected}",
        }:
            raise ValueError("origin push URL does not match gh_repo")
        if git(["ls-remote", "--heads", "origin", f"refs/heads/{branch}"], repo, log).stdout:
            raise ValueError("remote branch already exists")
    with worktree(job, spec, "apply", commit, log, branch) as target:
        stage_fixture(target, spec)
        changed = apply_index(patch, target, spec, log)
        expected_patch = git(["diff", "--cached", "--binary", "--full-index"], target, log).stdout
        wrap = setup(target, cfg, log)
        acceptance = invoke(wrap(spec["acceptance"]["command"], cfg), target, log)
        verify_index(target, changed, log)
        staged = git(["diff", "--cached", "--name-only", "--no-renames", "-z"], target, log)
        if {os.fsdecode(p) for p in staged.stdout.split(b"\0") if p} != set(changed):
            raise ValueError("setup or acceptance changed the staged path list")
        # Recheck the staged bytes as well as the filenames after trusted setup and tests.
        replacement = git(["diff", "--cached", "--binary", "--full-index"], target, log).stdout
        if replacement != expected_patch:
            raise ValueError("setup or acceptance changed the staged patch")
        git(["commit", "-m", spec["pr_title"]], target, log)
        url = publisher(repo, target, spec, cfg, branch, sha, log)
    return {"apply_status": "applied", "branch": branch, "pr_url": url,
            "acceptance_exit": acceptance.returncode}


def cleanup(job, specs, log):
    for repo in {repo_path(spec) for spec in specs}:
        entries = git(["worktree", "list", "--porcelain", "-z"], repo, log).stdout
        for field in entries.split(b"\0"):
            if field.startswith(b"worktree "):
                path = Path(os.fsdecode(field.removeprefix(b"worktree ")))
                if path.parent == job / "worktrees":
                    git(["worktree", "remove", "--force", str(path)], repo, log)
        git(["worktree", "prune"], repo, log)
