"""Pi stream metrics distinguish model events from process output."""
import json
import os
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
import tempfile
import time
import unittest
from unittest.mock import patch

import llmbench as L
from tests.test_pi_tools import config


class PiStreamMetricTests(unittest.TestCase):
    def test_timestamps_and_rate_use_nonempty_stream_deltas(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome(ttft_model_s=0)
        backend.parse_line(outcome, json.dumps({"type": "message_start", "message": {"role": "assistant"}}))
        def event(kind, delta):
            return json.dumps({"type": "message_update", "assistantMessageEvent": {
                "type": kind, "contentIndex": 0, "delta": delta}})
        with patch.object(L.time, "monotonic", side_effect=[10.0, 11.0, 12.0]):
            backend.parse_line(outcome, event("thinking_delta", "thinking"))
            backend.parse_line(outcome, event("text_delta", "hello"))
            backend.parse_line(outcome, event("text_delta", " world"))
        self.assertEqual(outcome._pi_first_reasoning_at, 10.0)
        self.assertEqual(outcome._pi_first_text_at, 11.0)
        self.assertEqual(outcome._pi_text_intervals, 1)
        self.assertEqual(outcome._pi_text_seconds, 1.0)

    def test_single_delta_and_buffered_burst_do_not_invent_rate(self):
        class Backend(L.PiBackend):
            def build(self, task, scratch):
                self._prompt = task['prompt']
                events = [{'type': 'message_start', 'message': {'role': 'assistant'}}]
                events += [{'type': 'message_update', 'assistantMessageEvent':
                            {'type': 'text_delta', 'contentIndex': 0, 'delta': 'x'}}] * task['count']
                events += [{'type': 'message_end', 'message': {'role': 'assistant',
                           'stopReason': 'stop', 'content': [{'type': 'text', 'text': 'pong'}]}}]
                script = 'print(' + repr('\n'.join(json.dumps(e) for e in events)) + ')'
                return [sys.executable, '-c', script], dict(os.environ)
        for count in (1, 3):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as scratch:
                outcome = Backend(config()).run({'prompt': 'hi', 'count': count}, scratch, lambda pid: None)
            self.assertIsNone(outcome.content_delta_rate)
            self.assertIsNotNone(outcome.ttft_first_text_event_s)

    def test_spawn_relative_clock_includes_process_creation(self):
        class Backend(L.CliBackend):
            name = 'pi'
            def build(self, task, scratch):
                self._prompt = task['prompt']
                return [sys.executable, '-c', 'print("ready")'], dict(os.environ)
        original = L.subprocess.Popen
        def slow_popen(*args, **kwargs):
            time.sleep(0.3)
            return original(*args, **kwargs)
        with tempfile.TemporaryDirectory() as scratch, patch.object(L.subprocess, 'Popen', side_effect=slow_popen):
            result = Backend(config()).run({'prompt': 'hi'}, scratch, lambda pid: None)
        self.assertGreaterEqual(result.ttft_s, 0.3)
        self.assertGreaterEqual(result.total_s, 0.3)

    def test_text_end_breaks_stream_interval_even_if_index_reused(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome(ttft_model_s=0)
        backend.parse_line(outcome, json.dumps({'type': 'message_start', 'message': {'role': 'assistant'}}))
        def event(kind, delta=''):
            return json.dumps({'type': 'message_update', 'assistantMessageEvent':
                               {'type': kind, 'contentIndex': 0, 'delta': delta}})
        with patch.object(L.time, 'monotonic', side_effect=[1.0, 2.0, 100.0, 101.0]):
            for kind, delta in [('text_delta', 'a'), ('text_delta', 'b'),
                                ('text_end', ''), ('text_delta', 'c'), ('text_delta', 'd')]:
                backend.parse_line(outcome, event(kind, delta))
        self.assertEqual(outcome._pi_text_intervals, 2)
        self.assertEqual(outcome._pi_text_seconds, 2.0)

    def test_reasoning_only_and_tool_only_have_no_text_event(self):
        backend = L.PiBackend(config())
        for kind in ('thinking_delta', 'toolcall_delta'):
            outcome = L.TaskOutcome(ttft_model_s=0)
            backend.parse_line(outcome, json.dumps({'type': 'message_start', 'message': {'role': 'assistant'}}))
            backend.parse_line(outcome, json.dumps({'type': 'message_update', 'assistantMessageEvent':
                               {'type': kind, 'contentIndex': 0, 'delta': 'x'}}))
            self.assertFalse(hasattr(outcome, '_pi_first_text_at'))
            self.assertEqual(hasattr(outcome, '_pi_first_reasoning_at'), kind == 'thinking_delta')

    def test_reasoning_summary_excludes_failed_streams(self):
        run = {'tasks': [{'status': 'pass', 'ttft_first_reasoning_s': 1},
                         {'status': 'error', 'ttft_first_reasoning_s': 100}]}
        self.assertEqual(L._ttft_reasoning_stats(run)['avg'], 1)

    def test_missing_and_malformed_pi_usage_remain_estimated(self):
        backend = L.PiBackend(config())
        for usage in ({'input': 0, 'output': 0, 'totalTokens': 0},
                      {'input': 'not-a-count', 'output': 7}):
            with self.subTest(usage=usage):
                outcome = L.TaskOutcome(ttft_model_s=0)
                backend.parse_line(outcome, json.dumps({'type': 'message_start', 'message': {'role': 'assistant'}}))
                backend.parse_line(outcome, json.dumps({'type': 'message_end', 'message': {
                    'role': 'assistant', 'stopReason': 'stop', 'usage': usage,
                    'content': [{'type': 'text', 'text': 'pong'}]}}))
                backend.finalize(outcome)
                self.assertEqual(outcome.token_source, 'estimate')

    def test_pi_prompt_usage_includes_cache_reads_and_writes_once(self):
        backend = L.PiBackend(config())
        for tools_mode in (False, True):
            with self.subTest(tools_mode=tools_mode):
                outcome = L.TaskOutcome(ttft_model_s=0)
                outcome._pi_tools_mode = tools_mode
                backend.parse_line(outcome, json.dumps({'type': 'message_start', 'message': {'role': 'assistant'}}))
                backend.parse_line(outcome, json.dumps({'type': 'message_end', 'message': {
                    'role': 'assistant', 'stopReason': 'stop',
                    'usage': {'input': 5, 'output': 7, 'cacheRead': 100, 'cacheWrite': 20},
                    'content': [{'type': 'text', 'text': 'pong'}]}}))
                self.assertEqual(outcome.prompt_tokens, 125)
                self.assertEqual(outcome.completion_tokens, 7)

    def test_partial_multiturn_usage_is_not_labeled_server_total(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome(ttft_model_s=0)
        for usage in ({'input': 10, 'output': 5}, {'input': 0, 'output': 0}):
            backend.parse_line(outcome, json.dumps({'type': 'message_start', 'message': {'role': 'assistant'}}))
            backend.parse_line(outcome, json.dumps({'type': 'message_end', 'message': {
                'role': 'assistant', 'stopReason': 'stop', 'usage': usage,
                'content': [{'type': 'text', 'text': 'pong'}]}}))
        backend.finalize(outcome)
        self.assertEqual(outcome.token_source, 'estimate')

    def test_failed_response_with_partial_text_is_not_a_success(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome(ttft_model_s=0)
        backend.parse_line(outcome, json.dumps({'type': 'message_start', 'message': {'role': 'assistant'}}))
        backend.parse_line(outcome, json.dumps({'type': 'message_end', 'message': {
            'role': 'assistant', 'stopReason': 'error', 'errorMessage': 'stream failed',
            'content': [{'type': 'text', 'text': 'pong'}]}}))
        self.assertEqual(outcome.error, 'stream failed')

    def test_interleaved_outcomes_and_multiturn_do_not_share_intervals(self):
        backend = L.PiBackend(config())
        first, second = L.TaskOutcome(ttft_model_s=0), L.TaskOutcome(ttft_model_s=0)
        start = json.dumps({'type': 'message_start', 'message': {'role': 'assistant'}})
        end = json.dumps({'type': 'message_end', 'message': {'role': 'assistant', 'content': []}})
        delta = json.dumps({'type': 'message_update', 'assistantMessageEvent':
                            {'type': 'text_delta', 'contentIndex': 0, 'delta': 'x'}})
        for outcome in (first, second):
            backend.parse_line(outcome, start)
        with patch.object(L.time, 'monotonic', side_effect=[1., 10., 2., 11., 100., 102.]):
            backend.parse_line(first, delta)
            backend.parse_line(second, delta)
            backend.parse_line(first, delta)
            backend.parse_line(second, delta)
            backend.parse_line(first, end)
            backend.parse_line(first, start)
            backend.parse_line(first, delta)
            backend.parse_line(first, delta)
        self.assertEqual((first._pi_text_intervals, first._pi_text_seconds), (2, 3.))
        self.assertEqual((second._pi_text_intervals, second._pi_text_seconds), (1, 1.))
        self.assertFalse(hasattr(first, '_pi_first_reasoning_at'))

    def test_tool_response_excludes_later_assistant_events(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome(ttft_model_s=0)
        outcome._pi_tools_mode = True
        backend.parse_line(outcome, json.dumps({'type': 'message_start', 'message': {'role': 'assistant'}}))
        backend.parse_line(outcome, json.dumps({'type': 'message_end', 'message': {'role': 'assistant', 'content': []}}))
        backend.parse_line(outcome, json.dumps({'type': 'message_update', 'assistantMessageEvent': {
            'type': 'thinking_delta', 'delta': 'later'}}))
        self.assertFalse(hasattr(outcome, '_pi_first_reasoning_at'))


@unittest.skipUnless(shutil.which('pi'), 'pi executable is unavailable')
class PiGenericEndpointTests(unittest.TestCase):
    def test_real_pi_streams_from_generic_endpoint_without_metrics_route(self):
        requests = []
        state = {'usage': None}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                requests.append(('GET', self.path))
                self.send_error(404)
            def do_POST(self):
                requests.append(('POST', self.path))
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                def emit(delta, finish=None):
                    event = {'id': 'x', 'object': 'chat.completion.chunk', 'created': 1,
                             'model': 'test', 'timings': {'predicted_per_second': 9999}, 'choices': [{'index': 0, 'delta': delta,
                                                          'finish_reason': finish}]}
                    self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
                    self.wfile.flush()
                emit({'role': 'assistant', 'reasoning_content': 'think'})
                emit({'content': 'pon'})
                time.sleep(0.3)
                emit({'content': 'g'})
                emit({}, 'stop')
                if state['usage'] is not None:
                    usage = {'id': 'x', 'object': 'chat.completion.chunk', 'created': 1,
                             'model': 'test', 'choices': [], 'usage': state['usage']}
                    self.wfile.write(('data: ' + json.dumps(usage) + '\n\n').encode())
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = config(endpoint=f'http://127.0.0.1:{server.server_port}/v1')
            cases = [(None, 'estimate'),
                     ({'prompt_tokens': 125, 'completion_tokens': 7, 'total_tokens': 132,
                       'prompt_tokens_details': {'cached_tokens': 100}}, 'server'),
                     ({'prompt_tokens': 125, 'completion_tokens': 7, 'total_tokens': 132,
                       'completion_tokens_details': {'reasoning_tokens': 'unknown'}}, 'server')]
            for usage, source in cases:
                state['usage'] = usage
                with self.subTest(usage=usage), tempfile.TemporaryDirectory() as scratch:
                    outcome = L.PiBackend(cfg).run({'prompt': 'reply pong'}, scratch, lambda pid: None)
                    self.assertIsNone(outcome.error)
                    self.assertEqual(outcome.text, 'pong')
                    self.assertIsNotNone(outcome.ttft_first_reasoning_s)
                    self.assertIsNotNone(outcome.ttft_first_text_event_s)
                    self.assertGreater(outcome.content_delta_rate, 0)
                    self.assertLess(outcome.content_delta_rate, 100)
                    self.assertIsNone(outcome.content_chunks)
                    self.assertEqual(outcome.token_source, source)
                    if usage is not None:
                        self.assertEqual(outcome.prompt_tokens, 125)
                        self.assertEqual(outcome.completion_tokens, 7)
            backend = L.PiBackend(cfg)
            def concurrent_run(_):
                with tempfile.TemporaryDirectory() as scratch:
                    return backend.run({'prompt': 'reply pong'}, scratch, lambda pid: None)
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(concurrent_run, range(2)))
            self.assertEqual([r.text for r in results], ['pong', 'pong'])
            self.assertTrue(all(r.content_delta_rate is not None for r in results))
            self.assertEqual(requests, [('POST', '/v1/chat/completions')] * (len(cases) + 2))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
