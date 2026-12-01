#!/usr/bin/env python3
"""Summarize complete attempt records without inventing missing token usage."""
import argparse
import json
from pathlib import Path


def outcome(record):
    target_accepted = bool(record['accepted'])
    delegated = record['arm'] == 'qwen'
    qwen_ran = any(
        type(worker.get('model_calls')) is int and worker['model_calls'] > 0
        for worker in record.get('worker_usage', [])
    )
    return {
        'takeover': delegated and target_accepted and not qwen_ran,
        'qwen_accepted': int(delegated and target_accepted and qwen_ran),
    }


def summarize(records):
    groups = {}
    for r in records:
        key = (r['client'], r['arm'], r['task_class'])
        groups.setdefault(key, []).append(r)
    result = []
    for (client, arm, cls), rows in sorted(groups.items()):
        target_accepted = sum(bool(r['accepted']) for r in rows)
        outcomes = [outcome(r) for r in rows]
        qwen_accepted = sum(item['qwen_accepted'] for item in outcomes)
        accepted = qwen_accepted if arm == 'qwen' else target_accepted
        usages = [r.get('upper_usage') for r in rows]
        complete = all(u is not None for u in usages)
        tokens = sum(u['input'] + u['output'] for u in usages) if complete else None
        cached = sum(u['cached_input'] for u in usages) if complete else None
        result.append({'client': client, 'arm': arm, 'task_class': cls, 'attempts': len(rows),
                       'accepted': accepted, 'acceptance_rate': accepted / len(rows),
                       'target_accepted': target_accepted, 'qwen_accepted': qwen_accepted,
                       'takeovers': sum(item['takeover'] for item in outcomes),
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
