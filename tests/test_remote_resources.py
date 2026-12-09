"""Remote host resource snapshots and CLI selection."""
import argparse
import json
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_improvements import config, result

import llmbench as L


class RemoteResourceTests(unittest.TestCase):
    def test_cli_accepts_remote_wrapper_for_run_and_sample(self):
        p = L.build_parser()
        self.assertEqual(p.parse_args(['run', '-lgts', 'example:4321']).lgtserver, 'example:4321')
        self.assertEqual(p.parse_args(['sample', '--lgtserver', 'example:4321']).lgtserver, 'example:4321')

    def test_invalid_addresses_and_local_defaults(self):
        parser = L.build_parser()
        self.assertIsNone(parser.parse_args(['run']).lgtserver)
        for value in ['http://x:1', 'u:p@x:2', 'x:0', 'x:99999', 'x/path:2']:
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                L.lgt_address(value)
        self.assertEqual(L.lgt_address('[::1]:4321'), '[::1]:4321')

    def test_remote_sample_does_not_probe_local_accelerator(self):
        sampler = SimpleNamespace(samples=[], errors=[], start=lambda: None, stop=lambda: None)
        args = SimpleNamespace(container='ignored', lgtserver='example:4321', seconds=0, interval=1)
        with patch.object(L, 'NPUProber', side_effect=AssertionError('local probe')), \
                patch.object(L, 'RemoteResourceSampler', return_value=sampler):
            L.cmd_sample(args)

    def test_failures_are_nonfatal_and_do_not_fallback(self):
        for failure in [socket.timeout('timeout'), ValueError('HTTP 503'), json.JSONDecodeError('bad', 'x', 0)]:
            with self.subTest(failure=failure):
                sampler = L.RemoteResourceSampler(1, 'example:4321')
                with patch.object(sampler, '_get', side_effect=failure):
                    self.assertIsNone(sampler._sample_once())
                self.assertTrue(sampler.errors)
                self.assertEqual(sampler.samples, [])

    def test_concurrent_run_deduplicates_equivalent_snapshot_timestamps(self):
        cfg = config(lgtserver='example:4321', concurrency=2, repeat=1,
                     tasks=['smoke/pong', 'smoke/math-1'])
        def task_run(cfg, task, backend, prober, out, rep, log):
            row = result(task['id'])
            stamp = ('2026-01-01T00:00:00Z' if task['id'].endswith('pong')
                     else '2026-01-01T00:00:00+00:00')
            row['_remote_samples'] = [{'snapshot_at': stamp, 'npu': [], 'sys_cpu_pct': 10}]
            return row
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(L, 'NPUProber', return_value=SimpleNamespace(backend=None, container=None)), \
                patch.object(L, 'endpoint_preflight'), patch.object(L, 'host_facts', return_value={}), \
                patch.object(L, 'build_backend', return_value=object()), patch.object(L, 'run_one_task', side_effect=task_run):
            run = L.run_suite(cfg, tmp, lambda line: None)
        self.assertEqual(run['totals']['resources_run']['sample_count'], 1)
        self.assertTrue(all('_remote_samples' not in task for task in run['tasks']))

    def test_snapshot_preserves_zero_and_converts_mib(self):
        sampler = L.RemoteResourceSampler(1, 'example:4321')
        snapshot = {'updatedAt': '2026-01-01T00:00:00Z', 'cpu': {'util': 0},
                    'memory': {'total': 2048, 'free': 1024, 'cached': 512, 'swap_used': 0},
                    'gpu': [{'pci_addr': 'gpu0', 'util': 0, 'vram_used': 1024, 'power': 0}]}
        with patch.object(sampler, '_get', side_effect=[{'collector': 'running', 'snapshotAge': 0, 'error': None}, snapshot]):
            sample = sampler._sample_once()
        self.assertEqual(sample['sys_cpu_pct'], 0)
        self.assertEqual(sample['ram_used_gb'], 1)
        self.assertEqual(sample['file_cache_gb'], 0.5)
        self.assertIsNone(sample['page_cache_gb'])
        self.assertEqual(L.aggregate_resources([sample])['file_cache_gb']['avg'], 0.5)
        self.assertEqual(sample['npu'][0]['mem_used_mb'], 1024)
        self.assertEqual(sample['npu'][0]['core_pct'], 0)
        self.assertEqual(sample['npu'][0]['power_w'], 0)

    def test_http_invalid_json_and_server_error_are_nonfatal(self):
        state = {'body': b'{invalid', 'status': 200}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                self.send_response(state['status'])
                self.end_headers()
                self.wfile.write(state['body'])
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            sampler = L.RemoteResourceSampler(1, f'127.0.0.1:{server.server_port}')
            self.assertIsNone(sampler._sample_once())
            self.assertIn('JSONDecodeError', sampler.error)
            state['status'] = 503
            self.assertIsNone(sampler._sample_once())
            self.assertIn('HTTP 503', sampler.error)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_http_service_recovers_after_outage_without_fallback(self):
        state = {'status': 200, 'second': 0}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                self.send_response(state['status'])
                self.end_headers()
                payload = ({'collector': 'running', 'snapshotAge': 0} if self.path == '/health'
                           else {'updatedAt': f"2026-01-01T00:00:{state['second']:02d}Z"})
                self.wfile.write(json.dumps(payload).encode())
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            sampler = L.RemoteResourceSampler(1, f'127.0.0.1:{server.server_port}')
            self.assertIsNotNone(sampler._sample_once())
            state['status'] = 503
            self.assertIsNone(sampler._sample_once())
            self.assertIn('HTTP 503', sampler.errors[0])
            state.update(status=200, second=1)
            self.assertIsNotNone(sampler._sample_once())
            self.assertTrue(sampler.errors)  # recovered, but outage stays visible
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_partial_multigpu_snapshot_preserves_missing_sensors(self):
        sampler = L.RemoteResourceSampler(1, 'example:4321')
        health = {'collector': 'running', 'snapshotAge': 0, 'error': None}
        snapshot = {'updatedAt': '2026-01-01T00:00:00Z',
                    'memory': {'total': 1024},
                    'gpu': [{'pci_addr': 'gpu0', 'util': 45, 'power': None},
                            {'pci_addr': 'gpu1', 'vram_used': 2048}]}
        with patch.object(sampler, '_get', side_effect=[health, snapshot]):
            sample = sampler._sample_once()
        self.assertIsNone(sample['ram_used_gb'])
        self.assertIsNone(sample['sys_cpu_pct'])
        agg = L.aggregate_resources([sample])
        self.assertEqual([chip['chip'] for chip in agg['chips']], ['gpu0', 'gpu1'])
        self.assertEqual(agg['chips'][0]['power_w'], {})
        self.assertEqual(agg['chips'][1]['mem_used_gb']['avg'], 2)
        self.assertEqual(agg['chips'][1]['core_pct'], {})

    def test_clock_regression_is_reported_and_recovers_on_new_snapshot(self):
        sampler = L.RemoteResourceSampler(1, 'example:4321')
        health = {'collector': 'running', 'snapshotAge': 0, 'error': None}
        def snapshot(second):
            return {'updatedAt': f'2026-01-01T00:00:{second:02d}Z'}
        with patch.object(sampler, '_get', side_effect=[health, snapshot(20), health, snapshot(10),
                                                       health, snapshot(11), health, snapshot(20)]):
            self.assertIsNotNone(sampler._sample_once())
            self.assertIsNone(sampler._sample_once())
            self.assertTrue(sampler.errors)
            self.assertIsNotNone(sampler._sample_once())
            self.assertIsNone(sampler._sample_once())

    def test_stale_and_duplicate_snapshots_are_not_samples(self):
        sampler = L.RemoteResourceSampler(1, 'example:4321')
        health = {'collector': 'running', 'snapshotAge': 0, 'error': None}
        snapshot = {'updatedAt': '2026-01-01T00:00:00Z'}
        with patch.object(sampler, '_get', side_effect=[health, snapshot, health, snapshot,
                {'collector': 'running', 'snapshotAge': 100}]):
            self.assertIsNotNone(sampler._sample_once())
            self.assertIsNone(sampler._sample_once())
            self.assertIsNone(sampler._sample_once())
        self.assertIn('stale', sampler.error)
