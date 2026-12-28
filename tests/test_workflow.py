"""Native short-workflow suite contracts."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import llmbench as L
from tests.test_improvements import config

DECISION = "workflow_decision"
PATCH = "workflow_patch"
REFERENCE = Path(__file__).with_name("workflow_reference")


class WorkflowTests(unittest.TestCase):
    def test_native_selection(self):
        self.assertIn(DECISION, L.SUITES)
        self.assertIn(PATCH, L.SUITES)
        self.assertEqual([task["id"] for task in L.SUITES[DECISION]], [
            f"{DECISION}/{name}" for name in ("benchmark-audit", "binding-diagnosis",
                                              "source-review", "tool-recovery",
                                              "context-reconciliation", "release-evidence")
        ])
        self.assertEqual([task["id"] for task in L.SUITES[PATCH]], [
            f"{PATCH}/adapter-fallback", f"{PATCH}/config-migration",
        ])
        for backend in L.BACKENDS:
            expected = {"api": (57, 62, 64), "pi": (64, 69, 71)}.get(backend, (48, 48, 48))
            for suites, count in zip(([], ["full"], ["exhaustive"]), expected):
                with self.subTest(backend=backend, suites=suites):
                    tasks, _, _ = L.selected_tasks(config(backend=backend, suites=suites, tasks=[]))
                    self.assertEqual(len(tasks), count)
            for suite, eligible in ((DECISION, ("api", "pi")), (PATCH, ("pi",))):
                tasks, skipped, _ = L.selected_tasks(config(backend=backend, suites=[suite], tasks=[]))
                self.assertEqual(tasks, L.SUITES[suite] if backend in eligible else [])
                self.assertEqual(skipped, 0 if backend in eligible else len(L.SUITES[suite]))
        task_id = PATCH + "/config-migration"
        tasks, _, _ = L.selected_tasks(config(backend="pi", tasks=[task_id]))
        self.assertEqual([task["id"] for task in tasks], [task_id])

    def test_decision_json_contract(self):
        for task in L.SUITES[DECISION]:
            spec = task["verify"]
            grade = L.VERIFIERS[spec["type"]]
            expected = spec["expected"]
            answer = json.dumps(expected)
            key = next(iter(expected))
            duplicate = answer[:-1] + ', ' + json.dumps(key) + ': null}'
            for reply, flags in (
                (answer, (True, True, True)),
                ("```json\n" + answer + "\n```", (False, True, False)),
                (answer + "\n{}", (False, False, False)),
                (duplicate, (False, False, False)),
                (json.dumps({**expected, key: "wrong"}), (False, False, True)),
                (json.dumps({**expected, "unexpected": True}), (False, False, True)),
            ):
                with self.subTest(task=task["id"], reply=reply):
                    verdict = grade({"response": reply}, spec)
                    self.assertEqual(tuple(verdict[k] for k in ("passed", "content_ok", "format_ok")), flags)
        spec = L.SUITES[DECISION][3]["verify"]
        answer = {**spec["expected"], "can_report_success": 1}
        verdict = L.VERIFIERS[spec["type"]]({"response": json.dumps(answer)}, spec)
        self.assertFalse(verdict["checks"]["can_report_success"])

    def test_patch_grades_starters_references_and_scope(self):
        for task in L.SUITES[PATCH]:
            spec = task["verify"]
            name = spec["editable"]
            if name.endswith(".mjs") and not shutil.which("node"):
                continue
            grade = L.VERIFIERS[spec["type"]]
            with self.subTest(task=task["id"]), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                ctx = {"scratch": tmp, "setup": task["setup"]}
                for file, source in task["setup"].items():
                    (work / file).write_text(source, encoding="utf-8")
                self.assertFalse(grade(ctx, spec)["passed"])
                shutil.copyfile(REFERENCE / name, work / name)
                (work / ".pi-agent").mkdir()
                verdict = grade(ctx, spec)
                self.assertTrue(verdict["passed"], verdict)
                (work / "extra.txt").touch()
                self.assertFalse(grade(ctx, spec)["checks"]["file_scope"])
                (work / "extra.txt").unlink()
                visible = next(work.glob("visible.*"))
                visible.write_text("tampered")
                self.assertFalse(grade(ctx, spec)["checks"]["protected:" + visible.name])

    def test_patch_checks_scope_after_running_candidate(self):
        task = L.SUITES[PATCH][1]
        spec = task["verify"]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for file, source in task["setup"].items():
                (work / file).write_text(source, encoding="utf-8")
            (work / "migrate.py").write_text((REFERENCE / "migrate.py").read_text()
                                            + '\nopen("unexpected.txt", "w").close()\n')
            verdict = L.VERIFIERS[spec["type"]]({"scratch": tmp, "setup": task["setup"]}, spec)
            self.assertTrue(verdict["checks"]["file_scope"])
            self.assertFalse(verdict["checks"]["file_scope_after"])
            self.assertFalse(verdict["passed"])

    def test_patch_rejects_incomplete_repairs(self):
        mutations = {
            "adapter.mjs": (
                ('return (ordinary +', 'return ("" +'),
                ('brief = await getBrief();', 'brief = getBrief();'),
                ('+ brief).slice', '+ brief.trim()).slice'),
            ),
            "migrate.py": (
                ('deepcopy(config)', 'dict(config)'),
                ('type(schema) is not int', 'not isinstance(schema, int)'),
                (' or ident in seen', ''),
                ("    projects = config.get('projects')",
                 "    if schema == 2:\n        return deepcopy(config)\n    projects = config.get('projects')"),
            ),
        }
        for task in L.SUITES[PATCH]:
            spec = task["verify"]
            name = spec["editable"]
            if name.endswith(".mjs") and not shutil.which("node"):
                continue
            source = (REFERENCE / name).read_text()
            for before, after in mutations[name]:
                with self.subTest(name=name, mutation=before), tempfile.TemporaryDirectory() as tmp:
                    self.assertIn(before, source)
                    for file, starter in task["setup"].items():
                        Path(tmp, file).write_text(starter)
                    Path(tmp, name).write_text(source.replace(before, after))
                    verdict = L.VERIFIERS[spec["type"]]({"scratch": tmp, "setup": task["setup"]}, spec)
                    self.assertFalse(verdict["passed"])
                    self.assertTrue(verdict["checks"]["file_scope"])

    def test_patch_missing_runtime_and_failed_subprocess(self):
        task = L.SUITES[PATCH][0]
        spec = task["verify"]
        with tempfile.TemporaryDirectory() as tmp:
            for name, source in task["setup"].items():
                Path(tmp, name).write_text(source)
            ctx = {"scratch": tmp, "setup": task["setup"]}
            grade = L.VERIFIERS[spec["type"]]
            with patch.dict(L.os.environ, {"PATH": tmp}):
                verdict = grade(ctx, spec)
            self.assertFalse(verdict["passed"])
            self.assertIn("evaluation error", verdict["detail"])
            with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("node", 15)):
                verdict = grade(ctx, spec)
            self.assertFalse(verdict["passed"])
            self.assertIn("timed out", verdict["detail"])

    def test_decision_runner_empty_and_error_semantics(self):
        task = L.SUITES[DECISION][0]
        cfg = config()
        prober = SimpleNamespace(backend=None, container=None)
        for outcome, status in ((L.TaskOutcome(), "error"),
                                (L.TaskOutcome(reasoning="working"), "fail"),
                                (L.TaskOutcome(error="transport"), "error")):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(L, "ResourceSampler") as sampler:
                sampler.return_value.samples = []
                backend = SimpleNamespace(run=lambda *args: outcome)
                result = L.run_one_task(cfg, task, backend, prober, tmp, 0, lambda _: None)
                self.assertEqual(result["status"], status)

    def test_native_runner_outputs_and_compare(self):
        def respond(task, scratch, set_root):
            if task["suite"] == DECISION:
                text = "```json\n" + json.dumps(task["verify"]["expected"]) + "\n```"
                return L.TaskOutcome(text=text)
            self.assertEqual({p.name for p in Path(scratch).iterdir()}, {"migrate.py", "visible.py"})
            shutil.copyfile(REFERENCE / "migrate.py", Path(scratch, "migrate.py"))
            return L.TaskOutcome()

        ids = [DECISION + "/benchmark-audit", PATCH + "/config-migration"]
        cfg = config(backend="pi", tasks=ids, repeat=1, warmup=False)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(L, "NPUProber", return_value=SimpleNamespace(backend=None, container=None)), \
                patch.object(L, "ResourceSampler") as sampler, \
                patch.object(L, "endpoint_preflight"), patch.object(L, "host_facts", return_value={}), \
                patch.object(L, "cli_provenance", return_value={"binary": "/bin/pi", "version": "9.9.9"}), \
                patch.object(L, "build_backend", return_value=SimpleNamespace(run=respond)):
            sampler.return_value.samples = []
            run = L.run_suite(cfg, tmp, lambda _: None)
            self.assertEqual(run["host"]["pi"], {"binary": "/bin/pi", "version": "9.9.9"})
            L.write_outputs(run, tmp)
            saved = json.loads(Path(tmp, "run.json").read_text())
            decision, repair = saved["tasks"]
            self.assertEqual((decision["status"], repair["status"]), ("fail", "pass"))
            self.assertTrue(decision["verdict"]["content_ok"])
            self.assertFalse(decision["verdict"]["format_ok"])
            self.assertEqual(saved["totals"]["suites"][DECISION]["content"], 1)
            self.assertEqual(saved["totals"]["suites"][PATCH]["passed"], 1)
            artifact = Path(tmp, "tasks", ids[0].replace("/", "__") + ".md").read_text()
            self.assertIn('"format_ok": false', artifact)
            for command in (["report", tmp], ["compare", tmp, tmp]):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    L.main(command)
                self.assertIn(DECISION, output.getvalue())
                self.assertIn(PATCH, output.getvalue())
                self.assertNotIn("WARNING", output.getvalue())

    def test_workflow_identity_uses_bundled_content_not_location(self):
        root = Path(L.__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            shutil.copyfile(root / "llmbench.py", copy / "llmbench.py")
            bundle = copy / "tools/workflow"
            shutil.copytree(root / "tools/workflow", bundle)

            def fingerprints():
                code = ('import json, llmbench as L; print(json.dumps({t["id"]: L.task_fingerprint(t) '
                        'for tasks in L.SUITES.values() for t in tasks}))')
                return json.loads(subprocess.check_output([L.sys.executable, "-B", "-c", code], cwd=tmp))

            baseline = {t["id"]: L.task_fingerprint(t) for tasks in L.SUITES.values() for t in tasks}
            self.assertEqual(fingerprints(), baseline)
            keys = bundle / "answers.json"
            keys.write_text(keys.read_text().replace('"U-S"', '"other"'))
            changed = fingerprints()
            self.assertEqual({i for i in baseline if changed[i] != baseline[i]},
                             {DECISION + "/benchmark-audit"})
            fixture = bundle / "candidate/adapter-fallback/visible.mjs"
            fixture.write_text(fixture.read_text() + "\n// more\n")
            patched = fingerprints()
            self.assertEqual({i for i in changed if changed[i] != patched[i]},
                             {PATCH + "/adapter-fallback"})
            grader = bundle / "grade.py"
            grader.write_text(grader.read_text() + "\n# new revision\n")
            scored = fingerprints()
            self.assertEqual({i for i in patched if patched[i] != scored[i]},
                             {i for i in baseline if i.startswith("workflow_")})

    def test_native_list(self):
        result = subprocess.run([L.sys.executable, str(Path(L.__file__).resolve()), "list"],
                                cwd=tempfile.gettempdir(), check=True, capture_output=True, text=True)
        self.assertIn("[workflow_decision]", result.stdout)
        self.assertIn("[workflow_patch]", result.stdout)
