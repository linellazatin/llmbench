"""Pi tool-suite selection and first-response contract."""
import copy
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import llmbench as L


def config(**updates):
    values = dict(backend="pi", model="test", endpoint="http://localhost:1234/v1",
                  api_key="test", suites=[], tasks=[], repeat=1, max_tokens=None,
                  temperature=None, timeout=10, sample_interval=1, retries=0,
                  concurrency=1, warmup=False, npu_container=None,
                  dsh_api_key_env="KEY", codex_provider="test", pi_tools="",
                  pi_thinking="", context_tokens=0)
    values.update(updates)
    return L.RunConfig(**values)


class PiToolSuiteTests(unittest.TestCase):
    def test_tools_are_selectable_only_for_api_and_pi(self):
        for backend in L.BACKENDS:
            tasks, skipped, _ = L.selected_tasks(config(backend=backend, suites=["tools"]))
            self.assertEqual(len(tasks), 8 if backend in ("api", "pi") else 0, backend)
            self.assertEqual(skipped, 0 if backend in ("api", "pi") else 8, backend)

    def test_pi_build_uses_only_task_tools(self):
        task = L.TOOLS_TASKS[0]
        with tempfile.TemporaryDirectory() as scratch:
            cmd, env = L.PiBackend(config()).build(task, scratch)
            self.assertIn("--no-extensions", cmd)
            self.assertIn("--no-mcp", cmd)
            self.assertIn("--extension", cmd)
            self.assertEqual(cmd[cmd.index("--tools") + 1], "get_weather")
            with open(env["LLMBENCH_PI_TOOLS_FILE"]) as f:
                self.assertEqual(json.load(f), task["tools"])

    def test_first_assistant_tool_call_is_preserved_without_text(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome()
        outcome._pi_tools_mode = True
        outcome._pi_tools_ready = True
        backend.parse_line(outcome, json.dumps({"type": "message_start", "message": {"role": "assistant"}}))
        first = {"type": "message_end", "message": {"role": "assistant", "stopReason": "toolUse", "content": [
            {"type": "toolCall", "id": "call_0", "name": "get_weather", "arguments": {"city": "Tokyo"}}]}}
        later = {"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "content": [
            {"type": "text", "text": "incorrect later response"}]}}
        backend.parse_line(outcome, json.dumps(first))
        backend.parse_line(outcome, json.dumps(later))
        outcome.exit_code = 0
        backend.finalize(outcome)
        self.assertEqual(outcome.tool_calls, [{"id": "call_0", "name": "get_weather", "args": {"city": "Tokyo"}}])
        self.assertEqual(outcome.text, "")
        self.assertIsNone(outcome.error)

    def test_pi_presets_include_the_new_tasks(self):
        for suites, expected in (([], 64), (["full"], 69), (["exhaustive"], 71)):
            with self.subTest(suites=suites):
                tasks, _, _ = L.selected_tasks(config(suites=suites))
                self.assertEqual(len(tasks), expected)
        tasks, _, _ = L.selected_tasks(config(tasks=["tools/weather"]))
        self.assertEqual([task["id"] for task in tasks], ["tools/weather"])

    def test_stale_readiness_marker_is_removed_before_launch(self):
        with tempfile.TemporaryDirectory() as scratch:
            marker = os.path.join(scratch, "llmbench-tools-ready")
            with open(marker, "w") as f:
                f.write("ready")
            L.PiBackend(config()).build(L.TOOLS_TASKS[0], scratch)
            self.assertFalse(os.path.exists(marker))

    def test_concurrent_builds_keep_task_schemas_separate(self):
        backend = L.PiBackend(config())
        tasks = [L.TOOLS_TASKS[0], L.TOOLS_TASKS[4]]
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda pair: backend.build(*pair), zip(tasks, [first, second])))
            for task, (_, env) in zip(tasks, results):
                with open(env["LLMBENCH_PI_TOOLS_FILE"]) as f:
                    self.assertEqual(json.load(f), task["tools"])
            self.assertNotEqual(results[0][1]["LLMBENCH_PI_READY_FILE"],
                                results[1][1]["LLMBENCH_PI_READY_FILE"])

    def test_allowlist_changes_workload_fingerprint(self):
        current = L.TOOLS_TASKS[0]
        old = copy.deepcopy(current)
        old["backends"] = ["api"]
        self.assertNotEqual(L.task_fingerprint(old), L.task_fingerprint(current))

    def test_conflicting_pi_tools_is_rejected(self):
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaisesRegex(ValueError, "--pi-tools"):
                L.PiBackend(config(pi_tools="read")).build(L.TOOLS_TASKS[0], scratch)

    def test_missing_extension_readiness_is_an_error(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome(text="ANSWER: 56", exit_code=0)
        outcome._pi_tools_mode = True
        backend.finalize(outcome)
        self.assertTrue(outcome.error)

    def test_provider_error_is_not_a_verdict(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome()
        outcome._pi_tools_mode = True
        backend.parse_line(outcome, json.dumps({"type": "message_end", "message": {
            "role": "assistant", "stopReason": "error", "errorMessage": "HTTP 400"}}))
        outcome.exit_code = 0
        backend.finalize(outcome)
        self.assertEqual(outcome.error, "HTTP 400")

    def test_malformed_arguments_do_not_become_valid_calls(self):
        backend = L.PiBackend(config())
        outcome = L.TaskOutcome()
        outcome._pi_tools_mode = True
        backend.parse_line(outcome, json.dumps({"type": "message_start", "message": {"role": "assistant"}}))
        event = {"type": "message_end", "message": {"role": "assistant", "stopReason": "toolUse", "content": [
            {"type": "toolCall", "id": "1", "name": "get_weather", "arguments": {"city": "Tokyo"}, "argumentsError": "invalid JSON"}]}}
        backend.parse_line(outcome, json.dumps(event))
        self.assertEqual(len(outcome.tool_calls), 1)
        verdict = L.check_toolcall({"response": "", "tools": L.TOOLS_TASKS[0]["tools"], "tool_calls": outcome.tool_calls}, L.TOOLS_TASKS[0]["verify"])
        self.assertFalse(verdict["passed"])


@unittest.skipUnless(shutil.which("pi"), "pi executable is unavailable")
class PiToolIntegrationTests(unittest.TestCase):
    def test_real_pi_against_controlled_stream(self):
        cases = [
            ("weather", [("__http_error__", "")], None),
            ("weather", [("__server_error__", "")], None),
            ("weather", [("__stream_error__", "")], None),
            ("weather", [("__eof__", "")], None),
            ("weather", [("get_weather", '{"city":"Tokyo"}')], True),
            ("weather", [("get_weather", '{}')], False),
            ("weather", [("get_weather", '{"city":42}')], False),
            ("calc-eval", [("calculate", '{"expression":"128*46"}')], True),
            ("search", [("search_web", '{"query":"latest stable Python release"}')], True),
            ("email", [("send_email", '{"to":"alice@example.com","subject":"Meeting moved","body":"The meeting is now at 3pm."}')], True),
            ("booking", [("create_reservation", '{"name":"Bob Stone","date":"2026-08-14","guests":4}')], True),
            ("two-stocks", [("get_stock_price", '{"symbol":"AAPL"}'),
                            ("get_stock_price", '{"symbol":"MSFT"}')], True),
            ("weather", [("unknown", '{}')], False),
            ("weather", [("get_weather", '{"city":"Tokyo"')], False),
            ("weather", [("get_weather", '{"city":"Tokyo","extra":"a\nb"}')], False),
            ("multi", [("get_weather", '{"city":"Paris"}'),
                       ("calculate", '{"expression":"240*.15"}')], True),
            ("multi", [("get_weather", '{"city":"Paris"}'), ("calculate", '{}')], False),
            ("no-call-needed", [], True),
            ("weather", [("__timeout__", "")], None),
        ]
        state = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                state["requests"].append(body)
                kind = state["calls"][0][0] if state["calls"] else ""
                if kind == "__timeout__":
                    time.sleep(2)
                    return
                if kind in ("__http_error__", "__server_error__", "__stream_error__", "__eof__"):
                    if kind in ("__http_error__", "__server_error__"):
                        payload = b'{"error":{"message":"request failed"}}'
                        self.send_response(400 if kind == "__http_error__" else 500)
                    else:
                        payload = (b'data: {"error":{"message":"stream error"}}\n\ndata: [DONE]\n\n'
                                   if kind == "__stream_error__" else
                                   b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n')
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                calls = [{"index": i, "id": f"call_{i}", "type": "function",
                          "function": {"name": name, "arguments": args}}
                         for i, (name, args) in enumerate(state["calls"])]
                delta = {"role": "assistant"}
                if calls:
                    delta["tool_calls"] = calls
                else:
                    delta["content"] = "ANSWER: 56"
                def event(delta, reason):
                    return {"id": "test", "object": "chat.completion.chunk", "created": 1,
                            "model": "test", "choices": [{"index": 0, "delta": delta,
                                                          "finish_reason": reason}]}
                payload = ("data: " + json.dumps(event(delta, None)) + "\n\n" +
                           "data: " + json.dumps(event({}, "tool_calls" if calls else "stop")) +
                           "\n\ndata: [DONE]\n\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        class Sampler:
            def __init__(self, *_):
                self.samples = []
            def start(self):
                pass
            def stop(self):
                pass
            def set_root(self, _):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for name, calls, passed in cases:
                with self.subTest(name=name, calls=calls), tempfile.TemporaryDirectory() as scratch:
                    task = next(t for t in L.TOOLS_TASKS if t["id"] == "tools/" + name)
                    state.clear()
                    state.update(requests=[], calls=calls)
                    cfg = config(endpoint=f"http://127.0.0.1:{server.server_port}/v1",
                                 timeout=1 if calls and calls[0][0] == "__timeout__" else 10)
                    with patch.dict(os.environ, {"HOME": scratch}), patch.object(L, "ResourceSampler", Sampler):
                        result = L.run_one_task(cfg, task, L.PiBackend(cfg),
                                                SimpleNamespace(backend="none", container=None),
                                                scratch, 0, lambda _: None)
                    self.assertEqual(len(state["requests"]), 1)
                    if passed is None:
                        self.assertEqual(result["status"], "error")
                        self.assertTrue(result["error"])
                        continue
                    self.assertEqual(result["status"], "pass" if passed else "fail", result)
                    self.assertEqual(state["requests"][0]["tools"], task["tools"])
                    self.assertEqual(state["requests"][0]["messages"][0]["content"], task["system"])
                    with open(os.path.join(scratch, "tasks", task["id"].replace("/", "__") + ".md")) as f:
                        artifact = f.read()
                    if calls:
                        self.assertIn("## Tool calls", artifact)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
