#!/usr/bin/env python3
"""Summarize complete attempt records without inventing missing token usage."""
import argparse
import json
from pathlib import Path


def summarize(records):
    groups = {}
    for r in records:
        key = (r['client'], r['arm'], r['task_class'])
        groups.setdefault(key, []).append(r)
    result = []
    for (client, arm, cls), rows in sorted(groups.items()):
        accepted = sum(bool(r['accepted']) for r in rows)
        usages = [r.get('upper_usage') for r in rows]
        complete = all(u is not None for u in usages)
        tokens = sum(u['input'] + u['output'] for u in usages) if complete else None
        cached = sum(u['cached_input'] for u in usages) if complete else None
        result.append({'client': client, 'arm': arm, 'task_class': cls, 'attempts': len(rows),
                       'accepted': accepted, 'acceptance_rate': accepted / len(rows),
                       'wall_seconds': sum(r['total_seconds_including_independent_target_test'] for r in rows),
                       'upper_total_tokens': tokens, 'cached_input_tokens': cached,
                       'upper_tokens_per_accepted': tokens / accepted if accepted and tokens is not None else None,
                       'usage_complete': complete})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path, nargs='+')
    args = p.parse_args()
    records = [json.loads(path.read_text()) for directory in args.directory for path in sorted(directory.glob('*/result.json'))]
    print(json.dumps(summarize(records), indent=2))


if __name__ == '__main__':
    main()
