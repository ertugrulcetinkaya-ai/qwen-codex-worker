import importlib
import unittest


def load(name):
    return importlib.import_module(f"benchmarks.{name}")


class MeasurementTests(unittest.TestCase):
    def test_all_attempts_count_and_zero_is_not_divided(self):
        summarize = load('summarize').summarize
        base = {'client': 'x', 'arm': 'qwen', 'task_class': 'c', 'total_seconds_including_independent_target_test': 3}
        u = {'input': 10, 'output': 2, 'cached_input': 4, 'cache_creation': 1}
        rows = [dict(base, accepted=False, upper_usage=u), dict(base, accepted=True, upper_usage=u, worker_usage=[{"model_calls": 1}])]
        result = summarize(rows)[0]
        self.assertEqual(result['upper_tokens_per_accepted'], 24)
        self.assertEqual(result['cached_input_tokens'], 8)
        self.assertEqual(result['acceptance_rate'], .5)
        self.assertIsNone(summarize([dict(base, accepted=False, upper_usage=u)])[0]['upper_tokens_per_accepted'])
        self.assertIsNone(summarize([dict(base, accepted=True, upper_usage=None, worker_usage=[{"model_calls": 1}])])[0]['upper_tokens_per_accepted'])

    def test_takeover_is_a_target_pass_without_qwen_credit(self):
        module = load('summarize')
        record = {
            'client': 'fixture',
            'arm': 'qwen',
            'task_class': 'fixture',
            'accepted': True,
            'worker_usage': [{'model_calls': 0}],
            'total_seconds_including_independent_target_test': 1,
        }
        self.assertEqual(module.outcome(record), {'takeover': True, 'qwen_accepted': 0})
        result = module.summarize([record])[0]
        self.assertEqual(result['target_accepted'], 1)
        self.assertEqual(result['accepted'], 0)
        self.assertEqual(result['takeovers'], 1)
        self.assertIsNone(result['upper_tokens_per_accepted'])

    def test_worker_usage_is_linked_and_preserves_unknown(self):
        import json
        event = {'tool_use_result': {'structuredContent': {'handoff_id': 'job', 'validation': {'task_id': 'task', 'model_calls': 2, 'prompt_tokens': None, 'completion_tokens': 3}}}}
        parsed = load('run').worker_usage(json.dumps(event) + '\n' + json.dumps(event))
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]['handoff_id'], 'job')
        self.assertIsNone(parsed[0]['prompt_tokens'])

    def test_usage_normalizes_claude_and_codex_cache(self):
        usage = load('run').usage
        claude = '{"type":"result","usage":{"input_tokens":1,"cache_creation_input_tokens":2,"cache_read_input_tokens":3,"output_tokens":4}}'
        codex = '{"type":"turn.completed","usage":{"input_tokens":6,"cached_input_tokens":3,"output_tokens":4}}'
        self.assertEqual(usage(claude, 'claude')['input'], 6)
        self.assertEqual(usage(codex, 'codex')['cached_input'], 3)
        self.assertIsNone(usage('', 'codex'))


if __name__ == '__main__':
    unittest.main()
