#!/usr/bin/env python3
"""Enrich historical event records from this run; never fabricate missing usage."""
import difflib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('runner', HERE / 'run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
source = Path(sys.argv[1])
for root in map(Path, sys.argv[2:]):
    for result_file in root.glob('*/result.json'):
        r = json.loads(result_file.read_text())
        output = result_file.parent
        stdout = (output / 'events.jsonl').read_text()
        stderr = (output / 'client.stderr').read_text()
        target = Path(r['target'])
        r['trial_id'] = root.name + '/' + output.name
        r['worker_usage'] = runner.worker_usage(stdout)
        r['acceptance_test_unchanged'] = runner.sha(target / 'test/pilot_favorites_test.dart') == runner.TASK['test_sha256']
        if not r['acceptance_test_unchanged']:
            r['accepted'] = False
        r['startup_error_before_model'] = 'Input must be provided either through stdin or as a prompt argument' in stderr and not stdout.strip()
        if r['startup_error_before_model']:
            # CLI parser rejected argv before any session or model request existed.
            r['upper_usage'] = {'input': 0, 'output': 0, 'cached_input': 0, 'cache_creation': 0}
            r['usage_evidence'] = 'CLI argument parsing rejected the prompt before a model session'
        r['note'] = 'worker usage is linked from the structured MCP response; empty means no worker result observed'
        before = (source / runner.TASK['writable'][0]).read_text().splitlines(keepends=True)
        after = (target / runner.TASK['writable'][0]).read_text().splitlines(keepends=True)
        (output / 'target.patch').write_text(''.join(difflib.unified_diff(before, after, fromfile='a/' + runner.TASK['writable'][0], tofile='b/' + runner.TASK['writable'][0])))
        source_lib = source / 'lib'
        target_lib = target / 'lib'
        excluded = runner.TASK['writable'][0]
        paths = {str(p.relative_to(source)) for p in source_lib.rglob('*') if p.is_file()} | {str(p.relative_to(target)) for p in target_lib.rglob('*') if p.is_file()}
        unexpected = [p for p in sorted(paths) if p != excluded and (not (source/p).is_file() or not (target/p).is_file() or runner.sha(source/p) != runner.sha(target/p))]
        r['unexpected_lib_changes'] = unexpected
        if unexpected:
            r['accepted'] = False
        r.update(runner.outcome(r))
        result_file.write_text(json.dumps(r, indent=2) + '\n')
