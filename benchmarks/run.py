#!/usr/bin/env python3
"""Run paired benchmarks with isolated targets and auditable client events."""
import argparse
import difflib
import hashlib
import json
import shlex
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

if __package__:
    from .summarize import outcome
    from .virdim_project import load_task, prepare_target, tracked_contents
else:
    from summarize import outcome
    from virdim_project import load_task, prepare_target, tracked_contents

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MANIFEST = json.loads((HERE / 'manifest.json').read_text())
TASK = MANIFEST['tasks'][0]
SNAPSHOT = ['lib', 'test/pilot_favorites_test.dart', 'pubspec.yaml', 'pubspec.lock', '.dart_tool', 'build', '.pilot-deps']

VIRDIM_WORKER_MODEL = 'Qwen3.8-Flash-Next-oQ4e-mtp'
HANDOFF_TOOLS = ('qwen_handoff_prepare', 'qwen_handoff_run', 'qwen_handoff_apply')


def positive_seconds(value):
    seconds = int(value)
    if seconds < 1:
        raise argparse.ArgumentTypeError('expected a positive number of seconds')
    return seconds


def default_codex_model():
    config_path = Path.home() / '.codex/config.toml'
    try:
        with config_path.open('rb') as config:
            model = tomllib.load(config).get('model')
    except (OSError, tomllib.TOMLDecodeError):
        model = None
    if not isinstance(model, str) or not model.strip():
        raise ValueError('no default model in ~/.codex/config.toml; supply --codex-model')
    return model


def client_command(client, arm, model, worker, worker_model, tool_timeout, prompt):
    qwen = arm == 'qwen'
    env = {'QWEN_BASE_URL': 'http://127.0.0.1:8000/v1', 'QWEN_MODEL': worker_model}
    servers = {}
    if qwen:
        servers['qwen_worker'] = {
            'type': 'stdio',
            'command': str(worker / '.venv/bin/python'),
            'args': [str(worker / 'qwen_worker_server.py')],
            'env': env,
        }
    if client == 'claude':
        cmd = [
            'claude', '-p', '--model', model, '--effort', 'medium', '--setting-sources', '',
            '--strict-mcp-config', '--mcp-config', json.dumps({'mcpServers': servers}),
            '--output-format', 'stream-json', '--verbose', prompt, '--allowedTools',
            'Read', 'Edit', 'Write', 'Bash',
        ]
        if qwen:
            cmd.extend('mcp__qwen_worker__' + tool for tool in HANDOFF_TOOLS)
        return cmd

    cmd = [
        'codex', 'exec', '--ignore-user-config', '--ephemeral', '-s', 'workspace-write',
        '-m', model, '-c', 'model_reasoning_effort="medium"',
    ]
    if qwen:
        server = servers['qwen_worker']
        for key in ('command', 'args'):
            cmd.extend(['-c', f'mcp_servers.qwen_worker.{key}=' + json.dumps(server[key])])
        cmd.extend(['-c', f'mcp_servers.qwen_worker.tool_timeout_sec={tool_timeout}'])
        for key, value in env.items():
            cmd.extend(['-c', f'mcp_servers.qwen_worker.env.{key}=' + json.dumps(value)])
        for tool in HANDOFF_TOOLS:
            cmd.extend(['-c', f'mcp_servers.qwen_worker.tools.{tool}.approval_mode="approve"'])
    return [*cmd, '--json', '--skip-git-repo-check', prompt]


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
                result = payload
                payload = result.get('structured_content') or result.get('structuredContent') or result
                if 'validation' not in payload:
                    for block in result.get('content', []):
                        if not isinstance(block, dict) or block.get('type') != 'text':
                            continue
                        try:
                            decoded = json.loads(block.get('text', ''))
                        except (TypeError, ValueError):
                            continue
                        if isinstance(decoded, dict) and 'validation' in decoded:
                            payload = decoded
                            break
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
    parser.add_argument('--prepared-project', type=Path, help='offline Flutter Samples project')
    parser.add_argument('--upstream-checkout', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--manifest', type=Path, help='Virdim task manifest (default: Flutter Samples)')
    parser.add_argument('--baseline-only', action='store_true', help='check only the expected failure')
    parser.add_argument('--only', choices=['codex-direct', 'codex-qwen', 'claude-direct', 'claude-qwen'], action='append')
    parser.add_argument('--validation-loopback-port', type=int, action='append', default=[])
    parser.add_argument('--validation-loopback-deny-port', type=int, action='append', default=[])
    parser.add_argument('--worker-model', help='override the Virdim worker model')
    parser.add_argument('--codex-model', help='override the default model in ~/.codex/config.toml')
    parser.add_argument('--claude-model', default=MANIFEST['client_models']['claude'])
    parser.add_argument('--worker-checkout', type=Path, default=Path('~/Tools/qwen-codex-worker-main'))
    parser.add_argument('--job-timeout-seconds', type=positive_seconds, default=600)
    parser.add_argument('--mcp-tool-timeout-seconds', type=positive_seconds, default=900)
    parser.add_argument('--client-timeout-seconds', type=positive_seconds, default=1500)
    args = parser.parse_args()
    if args.baseline_only and args.only:
        parser.error('--baseline-only cannot be combined with --only')

    virdim = args.manifest is not None
    try:
        task = load_task(args.manifest) if virdim else TASK
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if not virdim and args.worker_model:
        parser.error('--worker-model is available only for Virdim manifests')
    worker_model = (args.worker_model or VIRDIM_WORKER_MODEL) if virdim else MANIFEST['worker_model']
    schedule = [(None, None)] if args.baseline_only else [
        (client, arm) for client, arm in MANIFEST['schedule']
        if not args.only or f'{client}-{arm}' in args.only
    ]
    models = {'claude': args.claude_model}
    if any(client == 'codex' for client, _ in schedule):
        try:
            models['codex'] = args.codex_model or default_codex_model()
        except ValueError as exc:
            parser.error(str(exc))
    worker = args.worker_checkout.expanduser().resolve()
    worker_head = None

    rev = subprocess.check_output(
        ['git', '-C', str(args.upstream_checkout), 'rev-parse', 'HEAD'], text=True
    ).strip()
    if rev != (task['revision'] if virdim else MANIFEST['revision']):
        raise SystemExit('incorrect upstream revision')
    if any(arm == 'qwen' for _, arm in schedule):
        if not (worker / 'qwen_worker_server.py').is_file() or not (worker / '.venv/bin/python').is_file():
            raise SystemExit('worker checkout requires qwen_worker_server.py and .venv/bin/python')
        worker_head = subprocess.check_output(
            ['git', '-C', str(worker), 'rev-parse', 'HEAD'], text=True
        ).strip()
    if virdim:
        if args.prepared_project is not None or args.validation_loopback_port:
            parser.error('Virdim builds from its revision and uses the manifest loopback policy')
        acceptance = task['acceptance']
        fixture = args.manifest.parent / acceptance['fixture']
        fixture_path = acceptance['target']
        fixture_hash = acceptance['sha256']
        argv = acceptance['argv']
        command = shlex.join(argv)
        expected_exit = acceptance['baseline']['exit']
        expected_markers = acceptance['baseline']['markers']
        writable = task['write_paths']
        read_only = [*task['read_paths'], fixture_path]
    else:
        if args.prepared_project is None:
            parser.error('Flutter Samples requires --prepared-project')
        for name, expected in MANIFEST['worker_source_sha256'].items():
            if sha((worker if worker_head else REPO) / name) != expected:
                raise SystemExit('worker source differs from manifest: ' + name)
        source = args.prepared_project.resolve()
        writable = task['writable']
        if sha(source / writable[0]) != task['source_sha256']:
            raise SystemExit('source hash differs from manifest')
        if tree_sha(source, MANIFEST['prepared_project_hash_scopes']) != MANIFEST['prepared_project_sha256']:
            raise SystemExit('prepared project content differs from manifest')
        fixture = HERE / task['test_fixture']
        fixture_path = 'test/pilot_favorites_test.dart'
        fixture_hash = task['test_sha256']
        command = MANIFEST['accept_command']
        argv = ['/bin/sh', '-c', command]
        expected_exit = None
        expected_markers = ['[7, 7]']
        read_only = [fixture_path]
    if sha(fixture) != fixture_hash:
        raise SystemExit('acceptance fixture hash differs from manifest')

    args.results.mkdir(parents=True, exist_ok=True)
    for client, arm in schedule:
        trial = task['id'] + (f'-{client}-{arm}' if not args.baseline_only else '')
        output = args.results / trial
        output.mkdir(exist_ok=False)
        trial_started = time.monotonic()
        target = Path(tempfile.mkdtemp(prefix='qwen-benchmark-')) / 'project'
        if virdim:
            snapshot = prepare_target(
                args.upstream_checkout, task, target, fixture, call
            )
            validation_reads = snapshot
            loopback = {
                'validation_loopback': task['validation_loopback'],
                'validation_loopback_deny_ports': args.validation_loopback_deny_port,
            }
        else:
            shutil.copytree(source, target, symlinks=False)
            shutil.copy2(fixture, target / fixture_path)
            snapshot = validation_reads = SNAPSHOT
            loopback = {'validation_loopback_ports': args.validation_loopback_port}
        baseline = call(argv, target, 120)
        baseline_output = baseline[2] + baseline[3]
        (output / 'baseline.log').write_text(baseline_output)
        failed_as_expected = (
            (baseline[0] != 0 if expected_exit is None else baseline[0] == expected_exit)
            and all(marker in baseline_output for marker in expected_markers)
        )
        if not failed_as_expected:
            raise SystemExit(f'{trial}: baseline did not fail for expected reason')
        if args.baseline_only:
            print(f'{trial}: observed expected baseline failure (exit {baseline[0]})', flush=True)
            continue

        before = {name: (target / name).read_text().splitlines(keepends=True) for name in writable}
        if virdim:
            original_contents = tracked_contents(target, sha)
        request = {
            'target': str(target), 'task': task['instruction'], 'write_paths': writable,
            'read_only': read_only, 'snapshot_paths': snapshot,
            'validation_commands': [command], 'validation_read_paths': validation_reads,
            'validation_output_paths': ['.dart_tool', 'build'], **loopback,
        }
        common = 'Task: ' + task['instruction'] + ' Work only inside this disposable project. The independent acceptance command is: ' + command + '. Run it on the target and report the result. Do not change the acceptance test.'
        if virdim:
            common += (' Source files you may edit: ' + ', '.join(writable) +
                       '. Read-only context: ' + ', '.join(read_only) + '.')
        if arm == 'qwen':
            prompt = (
                common + ' Use the qwen_worker MCP managed handoff: call qwen_handoff_prepare with exactly '
                + json.dumps(request) + ', then qwen_handoff_run (profile non-thinking, job_timeout_seconds '
                + str(args.job_timeout_seconds) + '), inspect the patch, call qwen_handoff_apply with the '
                'returned patch SHA, and run the target acceptance command.'
            )
            if virdim:
                prompt += ' Stop and report any infrastructure error without retrying or taking over.'
            else:
                prompt += ' If delegation fails, you may take over; report all failures and interventions.'
        else:
            prompt = common + ' Solve the task yourself directly, without using Qwen or delegating.'
        cmd = client_command(
            client, arm, models[client], worker, worker_model, args.mcp_tool_timeout_seconds, prompt
        )
        code, client_time, stdout, stderr = call(cmd, target, args.client_timeout_seconds)
        (output / 'events.jsonl').write_text(stdout)
        (output / 'client.stderr').write_text(stderr)
        current_fixture = target / fixture_path
        fixture_unchanged = (not current_fixture.is_symlink() and current_fixture.is_file()
                             and sha(current_fixture) == fixture_hash)
        unexpected = []
        if virdim:
            current_contents = tracked_contents(target, sha)
            changed = {
                name for name in (original_contents.keys() & current_contents.keys())
                if original_contents[name] != current_contents[name]
            }
            changed.update(original_contents.keys() ^ current_contents.keys())
            invalid_writes = {name for name in writable if not current_contents.get(name)}
            unexpected = sorted(changed.difference(writable) | invalid_writes)
        if virdim and (not fixture_unchanged or unexpected):
            final = (None, 0, '', 'Acceptance skipped: the client changed read-only files.\n')
        else:
            final = call(argv, target, 120)
        if not virdim:
            fixture_unchanged = sha(current_fixture) == fixture_hash
        (output / 'target-test.log').write_text(final[2] + final[3])
        elapsed = time.monotonic() - trial_started
        patch = []
        for name in writable:
            path = target / name
            after = (path.read_text().splitlines(keepends=True)
                     if not path.is_symlink() and path.is_file() else [])
            patch.extend(difflib.unified_diff(
                before[name], after, fromfile='a/' + name, tofile='b/' + name
            ))
        (output / 'target.patch').write_text(''.join(patch))
        result = {'trial_id': args.results.name + '/' + trial, 'client': client, 'arm': arm, 'task_class': task.get('class', 'single-file behavior fix'), 'model_requested': models[client], 'client_exit': code, 'client_seconds': round(client_time, 3), 'total_seconds_including_independent_target_test': round(elapsed, 3), 'baseline_exit': baseline[0], 'accepted': final[0] == 0, 'target_test_exit': final[0], 'upper_usage': usage(stdout, client), 'worker_usage': worker_usage(stdout), 'target': str(target), 'acceptance_test_unchanged': fixture_unchanged, 'note': 'empty worker list means no linked worker result; do not infer usage from quota'}
        if arm == 'qwen':
            result.update(worker_model_requested=worker_model, worker_checkout_head=worker_head)
        if not virdim:
            source_lib, target_lib = source / 'lib', target / 'lib'
            paths = {str(p.relative_to(source)) for p in source_lib.rglob('*') if p.is_file()}
            paths |= {str(p.relative_to(target)) for p in target_lib.rglob('*') if p.is_file()}
            unexpected = [
                p for p in sorted(paths) if p not in writable and
                (not (source / p).is_file() or not (target / p).is_file() or
                 sha(source / p) != sha(target / p))
            ]
        result['unexpected_lib_changes'] = [name for name in unexpected if name.startswith('lib/')]
        if virdim:
            result['unexpected_project_changes'] = unexpected
        if not fixture_unchanged or unexpected:
            result['accepted'] = False
        result.update(outcome(result))
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
