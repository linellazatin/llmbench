"""Offline regressions for scoring, transport, metrics, and run reporting."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import llmbench as L


def task_named(suite, name):
    return next(t for t in L.SUITES[suite] if t["id"] == f"{suite}/{name}")


class JsonScoringTests(unittest.TestCase):
    def verdict(self, response):
        return L.check_constraints({"response": response},
                                   task_named("ifeval", "json-only")["verify"])

    def test_valid_pet(self):
        self.assertTrue(self.verdict(
            '{"name":"rex","age":3,"hobbies":["a","b","c"]}')["passed"])

    def test_rejects_fences_and_prose(self):
        pet = '{"name":"rex","age":3,"hobbies":["a","b","c"]}'
        for response in (f"```json\n{pet}\n```", f"Here is the pet: {pet}"):
            with self.subTest(response=response):
                self.assertFalse(self.verdict(response)["passed"])

    def test_nonstandard_json_constants_fail(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(value=value):
                self.assertFalse(self.verdict(
                    '{"name":"rex","age":3,"hobbies":["a","b","c"],"extra":'
                    + value + '}')["passed"])

    def test_validates_integer_and_list_items(self):
        for age, hobbies in (("old", ["a", "b", "c"]),
                             (True, ["a", "b", "c"]),
                             (3.5, ["a", "b", "c"]), (3, [1, 2, 3])):
            with self.subTest(age=age, hobbies=hobbies):
                self.assertFalse(self.verdict(json.dumps(
                    {"name": "rex", "age": age, "hobbies": hobbies}))["passed"])

    def test_non_objects_fail_without_crashing(self):
        for response in ('null', '42', 'true', '[]', '["name","age","hobbies"]',
                         '"name age hobbies"'):
            with self.subTest(response=response):
                self.assertFalse(self.verdict(response)["passed"])

    def test_float_shape_accepts_numbers_but_not_bool(self):
        spec = {"checks": [{"type": "json", "shape": {"x": "float"}}]}
        for value, expected in ((1, True), (1.5, True), (True, False), ("1", False)):
            with self.subTest(value=value):
                self.assertEqual(L.check_constraints(
                    {"response": json.dumps({"x": value})}, spec)["passed"], expected)


class TestSummaryTests(unittest.TestCase):
    TESTS = ("import unittest\nfrom solution import double\n"
             "class Test(unittest.TestCase):\n"
             " def test_one(self): self.assertEqual(double(2), 4)\n"
             " def test_two(self): self.assertEqual(double(0), 0)\n")

    def check_code(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            return L.check_code({"response": code, "out_dir": tmp,
                                 "task_id": "probe/code"}, {"tests": self.TESTS})

    def test_real_solution_passes_and_wrong_solution_fails(self):
        self.assertTrue(self.check_code("def double(n): return n * 2")["passed"])
        self.assertFalse(self.check_code("def double(n): return n")["passed"])

    def test_zero_partial_and_nonzero_exit_summaries_fail(self):
        for total, code in ((0, 0), (1, 0), (2, 0), (2, 1)):
            with self.subTest(total=total, exit_code=code):
                source = (f"print({json.dumps(json.dumps({'total': total, 'passed': total, 'failed': []}))})\n"
                          f"raise SystemExit({code})")
                self.assertFalse(self.check_code(source)["passed"])

    def test_code_cannot_pass_by_rewriting_test_file(self):
        code = ('from pathlib import Path\nPath("test.py").write_text("# replaced")\n'
                'def double(n): return n * 2\n')
        self.assertFalse(self.check_code(code)["passed"])

    def test_agentic_tests_must_be_unchanged(self):
        task = task_named("agentic", "fix-bug")
        with tempfile.TemporaryDirectory() as tmp:
            for name, content in task["setup"].items():
                Path(tmp, name).write_text(content)
            Path(tmp, "tests.py").write_text(
                'print(\'{"total":3,"passed":3,"failed":[]}\')\n')
            self.assertFalse(L.check_run({"scratch": tmp}, task["verify"])["passed"])

    def test_agentic_fixed_and_unfixed_solutions(self):
        task = task_named("agentic", "fix-bug")
        with tempfile.TemporaryDirectory() as tmp:
            for name, content in task["setup"].items():
                Path(tmp, name).write_text(content)
            self.assertFalse(L.check_run({"scratch": tmp}, task["verify"])["passed"])
            Path(tmp, "buggy.py").write_text("def double_total(nums): return 2 * sum(nums)\n")
            self.assertTrue(L.check_run({"scratch": tmp}, task["verify"])["passed"])

    def test_run_rejects_zero_tests_and_nonzero_exit(self):
        for total, exit_code in ((0, 0), (2, 1)):
            with self.subTest(total=total, exit_code=exit_code), tempfile.TemporaryDirectory() as tmp:
                Path(tmp, "tests.py").write_text(
                    f"print({json.dumps(json.dumps({'total': total, 'passed': total, 'failed': []}))})\n"
                    f"raise SystemExit({exit_code})\n")
                verdict = L.check_run({"scratch": tmp},
                                      {"cmd": [sys.executable, "tests.py"]})
                self.assertFalse(verdict["passed"])


class FakeResponse:
    status = 200

    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.reads = 0

    def read1(self, size):
        self.reads += 1
        return next(self.chunks)


class FakeConnection:
    sock = None

    def __init__(self, response):
        self.response = response

    def request(self, *args, **kwargs):
        pass

    def getresponse(self):
        return self.response

    def close(self):
        pass


class ApiStreamTests(unittest.TestCase):
    ANSWER = b'data: {"choices":[{"delta":{"content":"ANSWER: 408"}}]}\n\n'
    FINISH = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

    def chat(self, chunks):
        response = FakeResponse(chunks)
        with patch.object(L.http.client, "HTTPConnection",
                          return_value=FakeConnection(response)):
            result = L.ApiBackend("http://fake/v1", "m").chat(
                [{"role": "user", "content": "hi"}])
        return result, response

    def test_partial_eof_is_retryable_error(self):
        result, _ = self.chat([self.ANSWER, b""])
        self.assertIsNotNone(result.error)
        self.assertTrue(result.retryable)

    def test_done_stops_reading_immediately(self):
        result, response = self.chat([self.ANSWER + b"data: [DONE]\n\n", b""])
        self.assertIsNone(result.error)
        self.assertEqual(response.reads, 1)

    def test_finish_reason_allows_eof_without_done(self):
        result, _ = self.chat([self.ANSWER + self.FINISH, b""])
        self.assertIsNone(result.error)
        self.assertEqual(result.finish_reason, "stop")

    def test_usage_after_finish_is_collected_before_done(self):
        usage = b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}\n\n'
        result, _ = self.chat([self.ANSWER + self.FINISH, usage + b"data: [DONE]\n\n", b""])
        self.assertIsNone(result.error)
        self.assertEqual(result.total_tokens, 13)

    def test_reasoning_only_does_not_invent_content_ttft(self):
        event = b'data: {"choices":[{"delta":{"reasoning":"thinking"},"finish_reason":"length"}]}\n\n'
        result, _ = self.chat([event + b"data: [DONE]\n\n", b""])
        self.assertIsNone(result.ttft_first_content_s)
        self.assertIsNotNone(result.ttft_first_reasoning_s)

    def test_real_http_done_does_not_wait_for_connection_close(self):
        payload = self.ANSWER + self.FINISH + b"data: [DONE]\n\n"

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                # Leave the HTTP/1.1 connection open; the client must stop at DONE.

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                backend = L.ApiBackend(f"http://127.0.0.1:{server.server_port}/v1",
                                       "m", timeout=0.5)
                result = backend.chat([{"role": "user", "content": "hi"}])
                self.assertIsNone(result.error)
                self.assertEqual(result.text, "ANSWER: 408")
                self.assertLess(result.total_s, 0.5)
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_real_api_stream_interval_excludes_post_content_delay(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                for content in ('po', 'ng'):
                    payload = {'choices': [{'delta': {'content': content}}]}
                    self.wfile.write(('data: ' + json.dumps(payload) + '\n\n').encode())
                    self.wfile.flush()
                    if content == 'po':
                        time.sleep(0.3)
                time.sleep(0.4)
                self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
                self.wfile.flush()
        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                backend = L.ApiBackend(f'http://127.0.0.1:{server.server_port}/v1', 'm')
                outcome = backend.run({'prompt': 'hi'}, 'unused', lambda pid: None)
                self.assertIsNone(outcome.error)
                self.assertEqual(outcome.text, 'pong')
                self.assertIsNotNone(outcome.content_delta_rate)
                self.assertEqual(outcome._api_content_intervals, 1)
                self.assertLess(outcome._api_content_interval_seconds, outcome.total_s - 0.25)
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_content_interval_rate_excludes_reasoning_and_tool_gaps(self):
        backend = L.ApiBackend('http://fake/v1', 'm')
        chat = L.ChatResult()
        calls = {}
        def delta(value):
            backend._apply_delta(chat, {'delta': value}, 0, calls)
        with patch.object(L.time, 'monotonic', side_effect=[1., 2., 10., 11., 12., 20., 21.]):
            delta({'content': 'a'})
            delta({'content': 'b'})
            delta({'reasoning': 'think'})
            delta({'content': 'c'})
            delta({'content': 'd'})
            delta({'tool_calls': [{'index': 0, 'function': {'name': 'f'}}]})
            delta({'content': 'e'})
            delta({'content': 'f'})
        with patch.object(backend, 'chat', return_value=chat):
            outcome = backend.run({'prompt': 'hi'}, 'unused', lambda pid: None)
        self.assertEqual(outcome.ttft_first_text_event_s, 1.)
        self.assertEqual(outcome.content_delta_rate, 1.)
        self.assertEqual(chat.content_chunks, 6)
        with tempfile.TemporaryDirectory() as tmp, patch.object(L, 'ResourceSampler') as sampler:
            sampler.return_value.samples = []
            result = L.run_one_task(SimpleNamespace(backend='api', sample_interval=1),
                                    L.SMOKE_TASKS[0], SimpleNamespace(run=lambda *args: outcome),
                                    SimpleNamespace(backend=None, container=None), tmp, 0)
            artifact = Path(tmp, 'tasks', 'smoke__pong.md').read_text()
        self.assertEqual(result['api_stream_metrics']['text_intervals'], 3)
        self.assertEqual(result['api_stream_metrics']['text_interval_seconds'], 3.)
        self.assertEqual(result['content_delta_rate'], 1.)
        self.assertIn('request-relative', artifact)

    def test_api_delta_rate_requires_a_measurable_interval(self):
        backend = L.ApiBackend('http://fake/v1', 'm')
        for seconds, expected in ((0.0, None), (0.249, None), (0.25, 4.0)):
            with self.subTest(seconds=seconds):
                chat = L.ChatResult(text='pong', content_intervals=int(seconds > 0),
                                    content_interval_seconds=seconds)
                with patch.object(backend, 'chat', return_value=chat):
                    outcome = backend.run({'prompt': 'hi'}, 'unused', lambda pid: None)
                self.assertEqual(outcome.content_delta_rate, expected)

    def test_model_ttft_uses_first_reasoning_not_content(self):
        chat = L.ChatResult(text="pong", reasoning="thinking",
                            ttft_first_content_s=9, ttft_first_reasoning_s=1,
                            total_s=10, prompt_tokens=10, completion_tokens=900)
        backend = L.ApiBackend("http://fake/v1", "m")
        with patch.object(backend, "chat", return_value=chat):
            outcome = backend.run({"prompt": "hi"}, "unused", lambda pid: None)
        self.assertEqual(outcome.ttft_s, 9)
        self.assertEqual(outcome.ttft_model_s, 1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(L, "ResourceSampler") as sampler:
            sampler.return_value.samples = []
            result = L.run_one_task(
                SimpleNamespace(backend="api", sample_interval=2), L.SMOKE_TASKS[0],
                SimpleNamespace(run=lambda *args: outcome),
                SimpleNamespace(backend=None, container=None), tmp, 0)
        self.assertEqual(result["gen_tps"], 100)


class CliFailureTests(unittest.TestCase):
    def test_nonzero_exit_cannot_be_hidden_by_partial_text(self):
        for backend in (L.DshBackend, L.CodexBackend, L.ClaudeBackend,
                        L.PiBackend, L.OpenCodeBackend):
            with self.subTest(backend=backend.name):
                outcome = L.TaskOutcome(text="ANSWER: 408", exit_code=1,
                                        stderr_tail="provider failed")
                backend(SimpleNamespace()).finalize(outcome)
                self.assertIsNotNone(outcome.error)
                self.assertIn("provider failed", outcome.error)

    def test_finalize_preserves_the_original_transport_error(self):
        for backend in (L.DshBackend, L.CodexBackend, L.ClaudeBackend,
                        L.PiBackend, L.OpenCodeBackend):
            with self.subTest(backend=backend.name):
                outcome = L.TaskOutcome(exit_code=-9, error="timeout after 1s")
                backend(SimpleNamespace()).finalize(outcome)
                self.assertEqual(outcome.error, "timeout after 1s")

    def test_successful_cli_text_still_passes_finalize(self):
        for backend in (L.DshBackend, L.CodexBackend, L.ClaudeBackend,
                        L.PiBackend, L.OpenCodeBackend):
            with self.subTest(backend=backend.name):
                outcome = L.TaskOutcome(text="ANSWER: 408", exit_code=0)
                backend(SimpleNamespace()).finalize(outcome)
                self.assertIsNone(outcome.error)

    def test_stdin_feed_is_inside_deadline(self):
        class Backend(L.CliBackend):
            def build(self, task, scratch):
                return [sys.executable, "-c", "import time; time.sleep(1.5)"], None

            def stdin_for(self, task):
                return "x" * 384_000

        with tempfile.TemporaryDirectory() as tmp:
            start = time.monotonic()
            result = Backend(SimpleNamespace(timeout=0.1)).run(
                {"prompt": "hi"}, tmp, lambda pid: None)
            elapsed = time.monotonic() - start
        self.assertIn("timeout", result.error)
        self.assertLess(elapsed, 1.0)
        self.assertIsNotNone(result.exit_code)

    def test_deadline_still_applies_after_output_pipes_close(self):
        class Backend(L.CliBackend):
            def build(self, task, scratch):
                return [sys.executable, "-c",
                        "import os,time; os.close(1); os.close(2); time.sleep(1.5)"], None

        with tempfile.TemporaryDirectory() as tmp:
            result = Backend(SimpleNamespace(timeout=0.1)).run(
                {"prompt": "hi"}, tmp, lambda pid: None)
        self.assertIn("timeout", result.error)
        self.assertLess(result.total_s, 1.0)
        self.assertIsNotNone(result.exit_code)

    def test_large_stdin_is_delivered_without_deadlock(self):
        class Backend(L.CliBackend):
            def build(self, task, scratch):
                return [sys.executable, "-c", "import sys; print(len(sys.stdin.read()))"], None

            def stdin_for(self, task):
                return "x" * 384_000

            def parse_line(self, outcome, line):
                outcome.text += line

        with tempfile.TemporaryDirectory() as tmp:
            result = Backend(SimpleNamespace(timeout=5)).run(
                {"prompt": "hi"}, tmp, lambda pid: None)
        self.assertIsNone(result.error)
        self.assertEqual(result.text, "384000")


class ToolScoringTests(unittest.TestCase):
    def test_search_requests_current_information_and_preserves_call_contract(self):
        task = task_named("tools", "search")
        self.assertEqual(task["prompt"], "Search the web for the latest stable Python release.")
        old = dict(task, prompt="Find out who the first person to walk on the moon was.")
        self.assertNotEqual(L.task_fingerprint(task), L.task_fingerprint(old))
        for calls, expected in (([{"name": "search_web", "args": {"query": "latest Python release"}}], True),
                                ([{"name": "search_web", "args": {"query": ""}}], True),
                                ([], False),
                                ([{"name": "search_web", "args": {}}], False),
                                ([{"name": "search_web", "args": {"query": 42}}], False)):
            with self.subTest(calls=calls):
                verdict = L.check_toolcall({"response": "Python", "tools": task["tools"],
                                            "tool_calls": calls}, task["verify"])
                self.assertEqual(verdict["passed"], expected)

    def test_calls_must_match_the_advertised_argument_schema(self):
        for name, tool, args in (("search", "search_web", {}),
                                 ("search", "search_web", {"query": 42}),
                                 ("weather", "get_weather", []),
                                 ("weather", "not_a_tool", {"city": "Tokyo"}),
                                 ("booking", "create_reservation",
                                  {"name": "Bob Stone", "date": "2026-08-14", "guests": True})):
            task = task_named("tools", name)
            with self.subTest(name=name, tool=tool, args=args):
                verdict = L.check_toolcall({"response": "", "tools": task["tools"],
                    "tool_calls": [{"id": "1", "name": tool, "args": args}]}, task["verify"])
                self.assertFalse(verdict["passed"])

    def test_email_requires_the_requested_body(self):
        spec = task_named("tools", "email")["verify"]
        base = {"to": "alice@example.com", "subject": "Meeting moved"}
        for body, expected in ((None, False), ("wrong", False),
                               ("The meeting is now at 3pm.", True)):
            args = dict(base)
            if body is not None:
                args["body"] = body
            with self.subTest(body=body):
                verdict = L.check_toolcall({"response": "", "tool_calls": [
                    {"id": "1", "name": "send_email", "args": args}]}, spec)
                self.assertEqual(verdict["passed"], expected)


class ResourceReportTests(unittest.TestCase):
    def test_missing_readings_do_not_count_as_zero_and_peaks_are_not_means(self):
        def sample(cpu, mem, power=None):
            return {"sys_cpu_pct": cpu, "npu": [{"chip": 0, "core_pct": cpu,
                    "mem_used_mb": mem * 1024, "power_w": power}]}
        first = L.aggregate_resources([{"npu": None}, sample(10, 1)])
        later = L.aggregate_resources([sample(30, 9, 20), sample(100, 5)])
        merged = L.aggregate_run_resources([{"resources": first}, {"resources": later}])
        self.assertEqual(merged["sys_cpu_pct"]["avg"], 46.667)
        self.assertEqual(merged["sys_cpu_pct"]["peak"], 100)
        chip = merged["chips"][0]
        self.assertEqual(chip["core_pct"]["avg"], 46.667)
        self.assertEqual(chip["mem_used_gb"]["avg"], 5.0)
        self.assertEqual(chip["mem_used_gb"]["peak"], 9)
        self.assertEqual(chip["power_w"]["avg"], 20)

    def test_run_report_includes_later_chip_and_system_peaks(self):
        def result(name, count, values):
            resources = L.aggregate_resources([
                {"npu": [{"chip": 0, "core_pct": values[0],
                           "mem_used_mb": values[1] * 1024, "power_w": values[2]}],
                 "sys_cpu_pct": values[0], "ram_used_gb": values[1]}
                for _ in range(count)])
            return {"id": name, "suite": "smoke", "status": "pass", "error": None,
                    "verdict": {"passed": True}, "ttft_s": 1, "total_s": 2,
                    "decode_tps": None, "gen_tps": None, "overall_tps": None,
                    "resources": resources}
        tasks = [result("first", 1, (10, 1, 100)), result("later", 3, (90, 9, 200))]
        run = {"config": {"model": "m", "backend": "api", "endpoint": "fake",
                          "repeat": 1, "max_tokens": None, "temperature": None},
               "host": {}, "started_at": "now", "tasks": tasks,
               "totals": L.compute_totals(tasks)}
        report = L.render_report_md(run)
        self.assertIn("70.0 avg · 90 peak", report)
        self.assertIn("7.0 GB avg · 9.0 GB peak", report)
        self.assertIn("175.0 W avg", report)
        self.assertEqual(run["totals"]["resources_run"]["ram_used_gb"]["peak"], 9)
        # Reports re-rendered from old run.json files must also avoid first-task-only data.
        run["totals"]["resources_run"].pop("chips", None)
        self.assertIn("7.0 GB avg · 9.0 GB peak", L.render_report_md(run))


if __name__ == "__main__":
    unittest.main()
