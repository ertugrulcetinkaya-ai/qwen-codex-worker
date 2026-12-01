#!/usr/bin/env python3
"""Run a fixed, paired pilot with isolated targets and auditable client events."""
import argparse
import difflib
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

if __package__:
    from .summarize import outcome
else:
    from summarize import outcome

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MANIFEST = json.loads((HERE / 'manifest.json').read_text())
TASK = MANIFEST['tasks'][0]
SNAPSHOT = ['lib', 'test/pilot_favorites_test.dart', 'pubspec.yaml', 'pubspec.lock', '.dart_tool', 'build', '.pilot-deps']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_sha(root, scopes):
    digest = hashlib.sha256()
    for scope in scopes:
        path = root / scope
        if not path.exists():
            raise ValueError('missing baseline path: ' + scope)
        files = [path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file())
        for file in files:
            digest.update(str(file.relative_to(root)).encode() + b'\0')
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def call(args, cwd, timeout):
    start = time.monotonic()
    try:
        p = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
        return p.returncode, time.monotonic() - start, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        def decode(x):
            return x.decode(errors='replace') if isinstance(x, bytes) else x or ''
        return 124, time.monotonic() - start, decode(e.stdout), decode(e.stderr) + '\nTIMEOUT\n'


def usage(events, client):
    totals = {'input': 0, 'output': 0, 'cached_input': 0, 'cache_creation': 0}
    found = False
    for line in events.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if client == 'codex' and event.get('type') == 'turn.completed':
            u = event.get('usage', {})
            totals['input'] += u.get('input_tokens', 0)
            totals['output'] += u.get('output_tokens', 0)
            totals['cached_input'] += u.get('cached_input_tokens', 0)
            totals['cache_creation'] += u.get('cache_write_input_tokens', 0)
            found = True
        if client == 'claude' and event.get('type') == 'result' and event.get('usage'):
            u = event['usage']
            # Claude's uncached input, cache creation, and cache reads are disjoint.
            totals['input'] += u.get('input_tokens', 0) + u.get('cache_creation_input_tokens', 0) + u.get('cache_read_input_tokens', 0)
            totals['output'] += u.get('output_tokens', 0)
            totals['cached_input'] += u.get('cache_read_input_tokens', 0)
            totals['cache_creation'] += u.get('cache_creation_input_tokens', 0)
            found = True
    return totals if found else None


def worker_usage(events):
    results = []
    seen = set()
    for line in events.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        payload = (event.get('tool_use_result') or {}).get('structuredContent')
        if not isinstance(payload, dict):
            item = event.get('item') or {}
            payload = item.get('result') or {}
            if isinstance(payload, dict):
                payload = payload.get('structured_content', payload.get('structuredContent', payload))
        if not isinstance(payload, dict):
            continue
        validation = payload.get('validation')
        if not isinstance(validation, dict) or 'model_calls' not in validation:
            continue
        identity = (payload.get('handoff_id'), validation.get('task_id'))
        if identity in seen:
            continue
        seen.add(identity)
        results.append({'handoff_id': identity[0], 'task_id': identity[1], 'model': validation.get('model'),
                        'prompt_tokens': validation.get('prompt_tokens'), 'completion_tokens': validation.get('completion_tokens'),
                        'model_calls': validation.get('model_calls'), 'validated': validation.get('validated')})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared-project', required=True, type=Path, help='offline prepared project at pinned revision')
    parser.add_argument('--upstream-checkout', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--only', choices=['codex-direct', 'codex-qwen', 'claude-direct', 'claude-qwen'], action='append')
    parser.add_argument('--validation-loopback-port', type=int, action='append', default=[])
    args = parser.parse_args()
    rev = subprocess.check_output(['git', '-C', str(args.upstream_checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if rev != MANIFEST['revision']:
        raise SystemExit('incorrect upstream revision')
    for name, expected in MANIFEST['worker_source_sha256'].items():
        if sha(REPO / name) != expected:
            raise SystemExit('worker source differs from manifest: ' + name)
    source = args.prepared_project.resolve()
    if sha(source / TASK['writable'][0]) != TASK['source_sha256'] or sha(HERE / TASK['test_fixture']) != TASK['test_sha256']:
        raise SystemExit('source or acceptance fixture hash differs from manifest')
    if tree_sha(source, MANIFEST['prepared_project_hash_scopes']) != MANIFEST['prepared_project_sha256']:
        raise SystemExit('prepared project content differs from manifest')
    args.results.mkdir(parents=True, exist_ok=True)
    for client, arm in MANIFEST['schedule']:
        trial = TASK['id'] + '-' + client + '-' + arm
        if args.only and client + '-' + arm not in args.only:
            continue
        output = args.results / trial
        output.mkdir(exist_ok=False)
        trial_started = time.monotonic()
        target = Path(tempfile.mkdtemp(prefix='qwen-benchmark-')) / 'project'
        shutil.copytree(source, target, symlinks=False)
        shutil.copy2(HERE / TASK['test_fixture'], target / 'test/pilot_favorites_test.dart')
        command = MANIFEST['accept_command']
        baseline = call(['/bin/sh', '-c', command], target, 120)
        (output / 'baseline.log').write_text(baseline[2] + baseline[3])
        if baseline[0] == 0 or '[7, 7]' not in baseline[2] + baseline[3]:
            raise SystemExit(f'{trial}: baseline did not fail for expected reason')
        request = {'target': str(target), 'task': TASK['instruction'], 'write_paths': TASK['writable'],
                   'read_only': ['test/pilot_favorites_test.dart'], 'snapshot_paths': SNAPSHOT,
                   'validation_commands': [command], 'validation_read_paths': SNAPSHOT,
                   'validation_output_paths': ['.dart_tool', 'build'], 'validation_loopback_ports': args.validation_loopback_port}
        common = 'Task: ' + TASK['instruction'] + ' Work only inside this disposable project. The independent acceptance command is: ' + command + '. Run it on the target and report the result. Do not change the acceptance test.'
        if arm == 'qwen':
            prompt = (common + ' Use the qwen_worker MCP managed handoff: call qwen_handoff_prepare with exactly ' + json.dumps(request) +
                      ', then qwen_handoff_run (profile non-thinking, job_timeout_seconds 180), inspect the patch, call qwen_handoff_apply with the returned patch SHA, and run the target acceptance command. If delegation fails, you may take over; report all failures and interventions.')
        else:
            prompt = common + ' Solve the task yourself directly, without using Qwen or delegating.'
        server = REPO / 'qwen_worker_server.py'
        py = REPO / '.venv/bin/python'
        env = {'QWEN_BASE_URL': 'http://127.0.0.1:8000/v1', 'QWEN_MODEL': MANIFEST['worker_model']}
        if client == 'claude':
            config = {'mcpServers': {'qwen_worker': {'type': 'stdio', 'command': str(py), 'args': [str(server)], 'env': env}}}
            cmd = ['claude', '-p', '--model', MANIFEST['client_models'][client], '--effort', 'medium', '--setting-sources', '', '--strict-mcp-config', '--mcp-config', json.dumps(config), '--output-format', 'stream-json', '--verbose', prompt, '--allowedTools', 'Read', 'Edit', 'Write', 'Bash', 'mcp__qwen_worker__qwen_handoff_prepare', 'mcp__qwen_worker__qwen_handoff_run', 'mcp__qwen_worker__qwen_handoff_apply']
        else:
            cmd = ['codex', 'exec', '--ignore-user-config', '--ephemeral', '-s', 'workspace-write', '-m', MANIFEST['client_models'][client], '-c', 'model_reasoning_effort="medium"', '-c', 'mcp_servers.qwen_worker.command='+json.dumps(str(py)), '-c', 'mcp_servers.qwen_worker.args=['+json.dumps(str(server))+']', '-c', 'mcp_servers.qwen_worker.tool_timeout_sec=300']
            for name, value in env.items():
                cmd += ['-c', 'mcp_servers.qwen_worker.env.'+name+'='+json.dumps(value)]
            cmd += ['--json', '--skip-git-repo-check', prompt]
        code, client_time, stdout, stderr = call(cmd, target, 420)
        (output / 'events.jsonl').write_text(stdout)
        (output / 'client.stderr').write_text(stderr)
        final = call(['/bin/sh', '-c', command], target, 120)
        (output / 'target-test.log').write_text(final[2] + final[3])
        elapsed = time.monotonic() - trial_started
        before = (source / TASK['writable'][0]).read_text().splitlines(keepends=True)
        after = (target / TASK['writable'][0]).read_text().splitlines(keepends=True)
        (output / 'target.patch').write_text(''.join(difflib.unified_diff(before, after, fromfile='a/' + TASK['writable'][0], tofile='b/' + TASK['writable'][0])))
        result = {'trial_id': args.results.name + '/' + trial, 'client': client, 'arm': arm, 'task_class': TASK['class'], 'model_requested': MANIFEST['client_models'][client], 'client_exit': code, 'client_seconds': round(client_time, 3), 'total_seconds_including_independent_target_test': round(elapsed, 3), 'baseline_exit': baseline[0], 'accepted': final[0] == 0, 'target_test_exit': final[0], 'upper_usage': usage(stdout, client), 'worker_usage': worker_usage(stdout), 'target': str(target), 'acceptance_test_unchanged': sha(target / 'test/pilot_favorites_test.dart') == TASK['test_sha256'], 'note': 'empty worker list means no linked worker result; do not infer usage from quota'}
        source_lib, target_lib = source / 'lib', target / 'lib'
        paths = {str(p.relative_to(source)) for p in source_lib.rglob('*') if p.is_file()}
        paths |= {str(p.relative_to(target)) for p in target_lib.rglob('*') if p.is_file()}
        result['unexpected_lib_changes'] = [p for p in sorted(paths) if p not in TASK['writable'] and
                                            (not (source / p).is_file() or not (target / p).is_file() or
                                             sha(source / p) != sha(target / p))]
        if not result['acceptance_test_unchanged'] or result['unexpected_lib_changes']:
            result['accepted'] = False
        result.update(outcome(result))
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
