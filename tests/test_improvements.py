"""Regression coverage for workload identity, repeat statistics, and longctx."""
import argparse
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import llmbench as L


def config(**overrides):
    args = L.build_parser().parse_args(["run", "--no-warmup"])
    values = {key: getattr(args, key) for key in L.RunConfig.__dataclass_fields__
              if hasattr(args, key)}
    values.update(suites=[], tasks=["smoke/pong"], repeat=2)
    values.update(overrides)
    return L.RunConfig(**values)


def result(task_id, repeat=0, value=1.0, status="pass"):
    return {"id": task_id if repeat == 0 else f"{task_id}#r{repeat}",
            "task_id": task_id, "suite": task_id.split("/")[0],
            "repeat": repeat, "status": status,
            "verdict": {"passed": status == "pass"} if status != "error" else None,
            "error": "transport" if status == "error" else None,
            "ttft_s": value, "ttft_model_s": value, "total_s": value,
            "decode_tps": value, "gen_tps": value, "overall_tps": value,
            "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
            "token_source": "server", "resources": {}}


class SuiteSelectionTests(unittest.TestCase):
    variants = {"longctx/needle-100k-early", "longctx/needle-100k-late"}

    def ids(self, suites, **kwargs):
        selected, _, _ = L.selected_tasks(config(suites=suites, tasks=[], **kwargs))
        return {t["id"] for t in selected}

    def test_full_excludes_variants_but_keeps_the_base_100k_task(self):
        for backend in ("api", "pi"):
            with self.subTest(backend=backend):
                expected = {t["id"] for tasks in L.SUITES.values() for t in tasks
                            if backend in t.get("backends", L.BACKENDS)} - self.variants
                selected = self.ids(["full"], backend=backend)
                self.assertEqual(selected, expected)
                self.assertIn("longctx/needle-100k", selected)

    def test_exhaustive_is_full_plus_all_100k_variants(self):
        for backend in ("api", "pi"):
            with self.subTest(backend=backend):
                full = self.ids(["full"], backend=backend)
                exhaustive = self.ids(["exhaustive"], backend=backend)
                self.assertEqual(exhaustive, full | self.variants)
                self.assertEqual(exhaustive - full, self.variants)
                self.assertEqual(self.ids(["full", "exhaustive"], backend=backend), exhaustive)

    def test_explicit_longctx_suite_and_task_selection_still_reach_variants(self):
        self.assertTrue(self.variants <= self.ids(["longctx"]))
        for suites in ([], ["full"], ["exhaustive"]):
            selected, _, _ = L.selected_tasks(config(
                suites=suites, tasks=["longctx/needle-100k-early"]))
            self.assertEqual([t["id"] for t in selected], ["longctx/needle-100k-early"])
        self.assertFalse(any(task_id.startswith("longctx/") for task_id in self.ids([])))

    def test_exhaustive_still_respects_backend_and_context_gates(self):
        self.assertFalse(any(task_id.startswith("longctx/")
                             for task_id in self.ids(["exhaustive"], backend="codex")))
        selected, _, too_large = L.selected_tasks(config(
            suites=["exhaustive"], tasks=[], context_tokens=100_000, max_tokens=16_384))
        self.assertTrue(self.variants <= {t["id"] for t in too_large})
        self.assertFalse(self.variants & {t["id"] for t in selected})

    def test_cli_presets_reach_selection_with_expected_task_counts(self):
        for preset, count in (("full", 62), ("exhaustive", 64)):
            with self.subTest(preset=preset), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(L, "run_suite", return_value={}) as runner, \
                    patch.object(L, "write_outputs"), patch.object(L, "console_summary"), \
                    contextlib.redirect_stdout(io.StringIO()):
                args = L.build_parser().parse_args([
                    "run", "--backend", "api", "--model", "test", "--out", tmp,
                    "--endpoint", "http://127.0.0.1:1/v1", "--context-tokens", "0",
                    "--suites", preset])
                L.cmd_run(args)
                cfg = runner.call_args.args[0]
                self.assertEqual(cfg.suites, [preset])
                self.assertEqual(len(L.selected_tasks(cfg)[0]), count)

    def test_future_100k_variants_are_exhaustive_not_full(self):
        extra = L.task("longctx/needle-100k-extra", "new variant",
                       {"type": "answer", "value": "X"}, backends=["api", "pi"])
        with patch.dict(L.SUITES, {"longctx": [*L.LONGCTX_TASKS, extra]}):
            self.assertNotIn(extra["id"], self.ids(["full"]))
            self.assertIn(extra["id"], self.ids(["exhaustive"]))


class WorkloadTests(unittest.TestCase):
    def make_run(self, tasks):
        results = [result(t["id"]) for t in tasks]
        return {"config": {"backend": "api", "model": "m"}, "tasks": results,
                "totals": L.compute_totals(results),
                "workload": L.workload_manifest(tasks)}

    def compare(self, runs):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index, run in enumerate(runs):
                directory = Path(tmp, str(index))
                directory.mkdir()
                (directory / "run.json").write_text(json.dumps(run))
                paths.append(str(directory))
            saved = Path(tmp, "comparison.md")
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                L.cmd_compare(argparse.Namespace(run_dirs=paths, save=str(saved)))
            return capture.getvalue(), saved.read_text()

    def test_fingerprints_are_canonical_and_sensitive_to_task_inputs(self):
        task = L.SMOKE_TASKS[0]
        original = L.task_fingerprint(task)
        self.assertRegex(original, r"^[0-9a-f]{64}$")
        self.assertEqual(original, L.task_fingerprint(dict(reversed(list(task.items())))))
        for key, value in (("prompt", "changed"), ("verify", {"type": "exact", "value": "other"}),
                           ("system", "new system"), ("setup", {"data.txt": "new"}),
                           ("tools", [L.T_WEATHER])):
            with self.subTest(key=key):
                changed = {**task, key: value}
                self.assertNotEqual(original, L.task_fingerprint(changed))
        with patch.object(L, "SCORING_REVISION", L.SCORING_REVISION + 1):
            self.assertNotEqual(original, L.task_fingerprint(task))

    def test_python_executable_location_does_not_change_task_identity(self):
        task = copy.deepcopy(L.AGENTIC_TASKS[-1])
        original = L.task_fingerprint(task)
        with patch.object(L.sys, "executable", "/another/python"):
            task["verify"]["cmd"][0] = "/another/python"
            self.assertEqual(original, L.task_fingerprint(task))

    def test_manifest_is_order_independent_but_tracks_selection(self):
        tasks = L.SMOKE_TASKS
        manifest = L.workload_manifest(tasks)
        self.assertEqual(manifest, L.workload_manifest(list(reversed(tasks))))
        self.assertNotEqual(manifest["fingerprint"],
                            L.workload_manifest(tasks[:1])["fingerprint"])
        self.assertEqual(set(manifest["tasks"]), {t["id"] for t in tasks})

    def test_runner_records_effective_workload_and_repeat_identity(self):
        backend = SimpleNamespace(run=lambda *args: L.TaskOutcome(text="pong", total_s=1))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(L, "NPUProber", return_value=SimpleNamespace(backend=None, container=None)), \
                patch.object(L, "ResourceSampler") as sampler, \
                patch.object(L, "endpoint_preflight"), \
                patch.object(L, "host_facts", return_value={}), \
                patch.object(L, "build_backend", return_value=backend):
            sampler.return_value.samples = []
            run = L.run_suite(config(), tmp, lambda line: None)
        self.assertEqual(run["config"]["suites"], ["smoke"])
        self.assertEqual(run["workload"], L.workload_manifest([L.SMOKE_TASKS[0]]))
        self.assertEqual(len(run["tasks"]), 2)
        for task_result in run["tasks"]:
            self.assertEqual(task_result["task_fingerprint"],
                             run["workload"]["tasks"]["smoke/pong"])

    def test_matching_workloads_do_not_warn(self):
        run = self.make_run(L.SMOKE_TASKS)
        printed, saved = self.compare([run, run])
        self.assertNotIn("WARNING", printed)
        self.assertIn("workload fingerprint", saved)
        self.assertIn(run["workload"]["fingerprint"], saved)

    def test_same_ids_with_changed_definitions_warn_and_save_warning(self):
        changed = copy.deepcopy(L.SMOKE_TASKS)
        changed[0]["prompt"] += " changed"
        printed, saved = self.compare([self.make_run(L.SMOKE_TASKS), self.make_run(changed)])
        self.assertIn("WARNING", printed)
        self.assertIn("task definitions/scoring differ", saved)
        self.assertIn("smoke/pong", saved)

    def test_changed_task_sets_warn_even_with_same_task_count(self):
        old = L.task("longctx/needle-128k", "old", {"type": "answer", "value": "X"})
        current = next(t for t in L.LONGCTX_TASKS if t["id"] == "longctx/needle-100k")
        printed, saved = self.compare([self.make_run([old]), self.make_run([current])])
        self.assertIn("task IDs differ", printed)
        self.assertIn("longctx/needle-128k", saved)
        self.assertIn(current["id"], saved)

    def test_comparison_displays_only_verified_repeat_intervals(self):
        run = self.make_run([L.SMOKE_TASKS[0]])
        run["tasks"] = [result("smoke/pong", 0, 1), result("smoke/pong", 1, 3)]
        run["totals"] = L.compute_totals(run["tasks"])
        _, saved = self.compare([run, run])
        self.assertIn("±12.706", saved)
        self.assertIn("repeat means", saved)
        del run["totals"]["ci95_method"]
        _, saved = self.compare([run, run])
        self.assertNotRegex(saved, r"\d[\d.]* ±\d")

    def test_api_report_and_compare_show_interval_rate_with_legacy_missing(self):
        old = self.make_run([L.SMOKE_TASKS[0]])
        old['config'].update(endpoint='http://example/v1', repeat=1, max_tokens=None, temperature=None)
        old.update(started_at='legacy', host={})
        old['totals'].pop('content_delta_rate', None)
        current = copy.deepcopy(old)
        current['totals']['content_delta_rate'] = L.stats([2.0])
        self.assertIn('| API text delta intervals/s (approximate) | — |', L.render_report_md(old))
        self.assertIn('| API text delta intervals/s (approximate) | avg 2', L.render_report_md(current))
        _, comparison = self.compare([old, current])
        self.assertIn('| API text delta intervals/s (not tokens) | — | avg 2', comparison)

    def test_legacy_pi_report_and_compare_do_not_invent_stream_metrics(self):
        run = self.make_run([L.SMOKE_TASKS[0]])
        run['config'].update(backend='pi', endpoint='http://example/v1', repeat=1,
                             max_tokens=None, temperature=None)
        run.update(started_at='legacy', host={})
        for key in ('ttft_first_text_event_s', 'content_delta_rate'):
            run['totals'].pop(key, None)
        report = L.render_report_md(run)
        self.assertIn('| first text delta (spawn-relative) | — |', report)
        self.assertIn('| text stream (delta chunks/s; approximate) | — |', report)
        _, comparison = self.compare([run, run])
        self.assertIn('| pi first text delta (spawn-relative s) | — | — |', comparison)
        self.assertIn('| pi text delta intervals/s (not tokens) | — | — |', comparison)

    def test_legacy_runs_are_unknown_not_retroactively_fingerprinted(self):
        old = self.make_run(L.SMOKE_TASKS)
        del old["workload"]
        printed, saved = self.compare([old, self.make_run(L.SMOKE_TASKS)])
        self.assertIn("fingerprints unavailable", printed)
        self.assertIn("cannot be verified", saved)
        self.assertNotIn("workload", old)

    def test_cli_provenance_records_resolved_pi_version(self):
        self.assertIsNone(L.cli_provenance("api"))
        self.assertIsNone(L.cli_provenance("codex"))
        with patch.object(L.shutil, "which", return_value="/bin/pi"), \
                patch.object(L.subprocess, "run") as run:
            run.return_value = SimpleNamespace(returncode=0, stdout="1.12.0\n")
            self.assertEqual(L.cli_provenance("pi"), {"binary": "/bin/pi", "version": "1.12.0"})
        with patch.object(L.shutil, "which", return_value=None):
            self.assertEqual(L.cli_provenance("pi"), {"binary": None, "version": None})
        with patch.object(L.shutil, "which", return_value="/bin/pi"), \
                patch.object(L.subprocess, "run", side_effect=OSError("boom")):
            self.assertEqual(L.cli_provenance("pi"), {"binary": "/bin/pi", "version": None})

    def test_cli_provenance_leaves_failed_or_unreadable_versions_unknown(self):
        with patch.object(L.shutil, "which", return_value="/bin/pi"), \
                patch.object(L.subprocess, "run") as run:
            for status, stdout in ((1, "1.12.0\n"), (0, "error: no version\n"), (0, "")):
                with self.subTest(status=status, stdout=stdout):
                    run.return_value = SimpleNamespace(returncode=status, stdout=stdout)
                    self.assertEqual(L.cli_provenance("pi"), {"binary": "/bin/pi", "version": None})
            for error in (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte"),
                          L.subprocess.TimeoutExpired(["pi", "--version"], 30)):
                with self.subTest(error=error):
                    run.side_effect = error
                    self.assertEqual(L.cli_provenance("pi"), {"binary": "/bin/pi", "version": None})

    def test_compare_warns_on_changed_or_missing_pi_host_version(self):
        def pi_run(version):
            run = self.make_run([L.SMOKE_TASKS[0]])
            run["config"]["backend"] = "pi"
            if version is not None:
                run["host"] = {"pi": {"binary": "/bin/pi", "version": version}}
            return run
        _, saved = self.compare([pi_run("1.11.0"), pi_run("1.12.0")])
        self.assertIn("pi host version differs between runs", saved)
        self.assertIn("1.11.0", saved)
        self.assertIn("1.12.0", saved)
        _, saved = self.compare([pi_run("1.12.0"), pi_run("1.12.0")])
        self.assertNotIn("pi host version", saved)
        _, saved = self.compare([pi_run(None), pi_run("1.12.0")])
        self.assertIn("pi host version data missing", saved)
        # Non-pi runs never trigger the pi host checks.
        _, saved = self.compare([self.make_run([L.SMOKE_TASKS[0]]),
                                 self.make_run([L.SMOKE_TASKS[0]])])
        self.assertNotIn("pi host version", saved)

    def test_report_shows_pi_host_version_when_recorded(self):
        run = self.make_run([L.SMOKE_TASKS[0]])
        run["config"].update(backend="pi", endpoint="http://example/v1", repeat=1,
                             max_tokens=None, temperature=None)
        run.update(started_at="2026-01-01T00:00:00Z",
                   host={"pi": {"binary": "/bin/pi", "version": "1.12.0"}})
        report = L.render_report_md(run)
        self.assertIn("pi host: version `1.12.0` · `/bin/pi`", report)
        del run["host"]["pi"]
        self.assertNotIn("pi host:", L.render_report_md(run))


class RepeatStatisticsTests(unittest.TestCase):
    def test_one_repeat_never_uses_between_task_variation_as_a_ci(self):
        totals = L.compute_totals([result("s/easy", value=1), result("s/hard", value=100)])
        self.assertIsNone(totals["total_s_ci95"])
        self.assertIsNone(totals["suites"]["s"]["total_s_ci95"])

    def test_identical_repeat_means_have_zero_ci_despite_task_variation(self):
        rows = [result(task, repeat, value) for repeat in range(3)
                for task, value in (("s/easy", 1), ("s/hard", 100))]
        totals = L.compute_totals(rows)
        self.assertEqual(totals["total_s"]["avg"], 50.5)
        self.assertEqual(totals["total_s_ci95"], 0)
        self.assertEqual(totals["suites"]["s"]["total_s_ci95"], 0)
        self.assertEqual(totals["ci95_method"], "repeat-means-student-t")

    def test_two_repeat_ci_uses_student_t_on_repeat_means(self):
        # Workload means are 51 and 53; SE=1, t(0.975, df=1)=12.7062.
        rows = [result("s/a", 0, 1), result("s/b", 0, 101),
                result("s/a", 1, 3), result("s/b", 1, 103)]
        totals = L.compute_totals(rows)
        self.assertEqual(totals["total_s"]["avg"], 52)
        self.assertAlmostEqual(totals["total_s_ci95"], 12.706, places=3)
        self.assertAlmostEqual(L.stats_ci95([1, 3]), 12.706, places=3)

    def test_errors_missing_metrics_or_unbalanced_tasks_suppress_the_ci(self):
        base = [result("s/a", 0, 1), result("s/b", 0, 101),
                result("s/a", 1, 3), result("s/b", 1, 103)]
        for condition in ("error", "missing metric", "missing task", "duplicate", "unknown repeat"):
            rows = copy.deepcopy(base)
            if condition == "error":
                rows[-1] = result("s/b", 1, 103, "error")
            elif condition == "missing metric":
                rows[-1]["total_s"] = None
            elif condition == "missing task":
                rows.pop()
            elif condition == "duplicate":
                rows.append(copy.deepcopy(rows[-1]))
            else:
                del rows[-1]["repeat"]
            with self.subTest(condition=condition):
                totals = L.compute_totals(rows)
                self.assertIsNone(totals["total_s_ci95"])
                self.assertIsNone(totals["suites"]["s"]["total_s_ci95"])

    def test_suite_intervals_require_only_that_suites_complete_repeats(self):
        rows = [result("a/x", 0, 1), result("a/x", 1, 3), result("b/y", 0, 100)]
        totals = L.compute_totals(rows)
        self.assertIsNone(totals["total_s_ci95"])
        self.assertEqual(totals["suites"]["a"]["total_s_ci95"], 12.706)
        self.assertIsNone(totals["suites"]["b"]["total_s_ci95"])

    def test_report_and_console_show_only_verified_repeat_intervals(self):
        rows = [result("s/a", 0, 1), result("s/a", 1, 3)]
        totals = L.compute_totals(rows)
        run = {"config": {"backend": "api", "model": "m", "endpoint": "fake",
                          "repeat": 2, "temperature": None, "max_tokens": None},
               "totals": totals, "tasks": rows, "host": {}, "started_at": "now"}
        report = L.render_report_md(run)
        self.assertIn("±12.706", report)
        self.assertIn("repeat means", report)
        lines = []
        L.console_summary(run, lines.append)
        self.assertIn("±12.706", "\n".join(lines))
        del totals["ci95_method"]
        lines = []
        L.console_summary(run, lines.append)
        self.assertNotIn("±", "\n".join(lines))
        self.assertNotIn("±", L.render_report_md(run))


class RunElapsedTests(unittest.TestCase):
    """The suite wall clock reaches report.md, not just the console summary."""

    def run_dict(self, **overrides):
        rows = [result("smoke/pong", 0, 1), result("smoke/pong", 1, 3)]
        run = {"config": {"backend": "api", "model": "m", "endpoint": "fake",
                          "repeat": 2, "temperature": None, "max_tokens": None},
               "totals": L.compute_totals(rows), "tasks": rows, "host": {},
               "started_at": "2026-12-06T04:29:55.255Z"}
        run.update(overrides)
        return run

    def test_recorded_elapsed_is_rendered_in_report_and_console(self):
        run = self.run_dict(elapsed_s=1813.5,
                            finished_at="2026-12-06T05:00:08.778Z")
        report = L.render_report_md(run)
        self.assertIn("- started: 2026-12-06T04:29:55.255Z"
                      "  ·  finished: 2026-12-06T05:00:08.778Z\n"
                      "- elapsed: 30m 13s", report)
        lines = []
        L.console_summary(run, lines.append)
        self.assertIn("elapsed: 30m 13s", "\n".join(lines))

    def test_legacy_runs_derive_elapsed_from_timestamps(self):
        run = self.run_dict(finished_at="2026-12-06T04:30:55.255Z")
        self.assertIn("elapsed: 1m 00s", L.render_report_md(run))

    def test_unusable_stamps_yield_no_elapsed_label(self):
        for run in (self.run_dict(started_at="legacy"),
                    self.run_dict(started_at="legacy",
                                  finished_at="2026-12-06T05:00:08.778Z"),
                    self.run_dict(elapsed_s=None, finished_at=None)):
            report = L.render_report_md(run)
            self.assertNotIn("elapsed:", report)
            lines = []
            L.console_summary(run, lines.append)
            self.assertNotIn("elapsed:", "\n".join(lines))


class LongContextCoverageTests(unittest.TestCase):
    def test_existing_prompts_are_byte_for_byte_unchanged(self):
        digests = {
            "longctx/needle-8k": "94bba1007e6048c4e9430bf9e9dc33f73ad97d8262311fd11caf8886a62d6829",
            "longctx/multi-32k": "bb6799f6f051620e79636734f64263ce41ea100d3c3fe919532551d62b5a7470",
            "longctx/needle-100k": "d10ca4db24d19e858c7956a3bf93a9ed4462f78434170f251808db2ed15ce2d7"}
        tasks = {t["id"]: t for t in L.LONGCTX_TASKS}
        for task_id, digest in digests.items():
            self.assertEqual(hashlib.sha256(tasks[task_id]["prompt"].encode()).hexdigest(), digest)

    def test_suite_has_depth_seed_and_reasoning_coverage_without_raising_ceiling(self):
        tasks = L.LONGCTX_TASKS
        self.assertEqual(len(tasks), 7)
        self.assertEqual({t["longctx"]["kind"] for t in tasks},
                         {"retrieval", "aggregation", "multi-hop"})
        heavy = [t for t in tasks if "needle-100k" in t["id"]]
        self.assertEqual({tuple(t["longctx"]["positions"]) for t in heavy}, {(0.1,), (0.5,), (0.9,)})
        self.assertEqual(len({t["longctx"]["seed"] for t in heavy}), 3)
        self.assertTrue(all(t["min_context_tokens"] < 105_000 for t in tasks))
        for backend in ("api", "pi"):
            for context in (128_000, 131_072):
                selected, _, too_large = L.selected_tasks(config(
                    backend=backend, suites=["longctx"], tasks=[],
                    context_tokens=context, max_tokens=16_384))
                self.assertFalse(too_large)
                self.assertEqual({t["id"] for t in selected}, {t["id"] for t in tasks})
        selected, _, _ = L.selected_tasks(config(tasks=[]))
        self.assertFalse(any(t["suite"] == "longctx" for t in selected))

    def test_retrieval_ground_truth_and_published_depths(self):
        for task in L.LONGCTX_TASKS:
            if task.get("longctx", {}).get("kind") != "retrieval":
                continue
            lines = task["prompt"].splitlines()
            codes = [(i, line.split()[2]) for i, line in enumerate(lines)
                     if line.startswith("MAGIC CODE:")]
            with self.subTest(task=task["id"]):
                self.assertEqual(", ".join(code for _, code in codes), task["verify"]["value"])
                for (index, _), depth in zip(codes, task["longctx"]["positions"]):
                    self.assertAlmostEqual(index / len(lines), depth, delta=0.01)

    def test_aggregation_ground_truth_is_derived_from_target_records_not_decoys(self):
        task = next(t for t in L.LONGCTX_TASKS if t["id"] == "longctx/sum-32k")
        records = re.findall(r"^AUDIT batch=(\w+) accepted=(\d+)$", task["prompt"], re.M)
        target = sum(int(count) for batch, count in records if batch == "cedar")
        all_batches = sum(int(count) for _, count in records)
        self.assertEqual(len(records), 5)
        self.assertNotEqual(target, all_batches)
        self.assertEqual(task["verify"]["value"], target)
        self.assertTrue(L.check_math({"response": f"ANSWER: {target}"}, task["verify"])["passed"])
        self.assertFalse(L.check_math({"response": f"ANSWER: {all_batches}"}, task["verify"])["passed"])
        rebuilt = L._longctx_sum(401)
        self.assertEqual(rebuilt["prompt"], task["prompt"])

    def test_multi_hop_has_multiple_plausible_values(self):
        task = next(t for t in L.LONGCTX_TASKS if t["id"] == "longctx/hops-32k")
        values = re.findall(r"^VALUE key=\w+ code=(\w+)$", task["prompt"], re.M)
        self.assertGreaterEqual(len(values), 3)
        self.assertEqual(len(values), len(set(values)))
        self.assertTrue(all(re.fullmatch(r"[A-Z][0-9][A-Z][0-9]", value) for value in values))

    def test_multi_hop_follows_exactly_two_links_and_ignores_intermediate_value(self):
        task = next(t for t in L.LONGCTX_TASKS if t["id"] == "longctx/hops-32k")
        routes = dict(re.findall(r"^ROUTE key=(\w+) next=(\w+)$", task["prompt"], re.M))
        values = dict(re.findall(r"^VALUE key=(\w+) code=(\w+)$", task["prompt"], re.M))
        start = re.search(r"Start at key (\w+)\.", task["prompt"]).group(1)
        intermediate = routes[start]
        destination = routes[intermediate]
        self.assertNotEqual(values[intermediate], values[destination])
        self.assertEqual(task["verify"]["value"], values[destination])
        self.assertTrue(L.check_answer({"response": "ANSWER: " + values[destination]},
                                       task["verify"])["passed"])
        self.assertFalse(L.check_answer({"response": "ANSWER: " + values[intermediate]},
                                        task["verify"])["passed"])
        self.assertEqual(L._longctx_hops(402)["prompt"], task["prompt"])


if __name__ == "__main__":
    unittest.main()
