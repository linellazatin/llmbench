"""AMD telemetry parser, sysfs collector, and temperature report regressions."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llmbench as L


PLAN_CSV = """device,GPU use (%),VRAM Total Memory (B),VRAM Total Used Memory (B)
card0,0,17095983104,74694656
card1,0,34208743424,59949056
card2,0,536870912,16650240
"""

SHOWTEMP_CSV = """device,Temperature (Sensor edge) (C),Temperature (Sensor junction) (C),Temperature (Sensor memory) (C),GPU use (%),PCI Bus,VRAM Total Memory (B),VRAM Total Used Memory (B)
card0,33.0,33.0,54.0,0,0000:03:00.0,17095983104,74694656
card1,27.0,28.0,28.0,0,0000:07:00.0,34208743424,59949056
card2,36.0,N/A,N/A,0,0000:12:00.0,536870912,16650240
"""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def make_fake_sysfs(root: Path) -> None:
    """Create the minimum verified amdgpu + k10temp sysfs tree."""
    driver = root / "bus/pci/drivers/amdgpu"
    driver.mkdir(parents=True)
    for hwmon_idx, (bdf, util, used, total, temps, power_file, power) in enumerate((
        ("0000:03:00.0", 3, 15427858432, 17095983104,
         {"1": ("edge", 33000), "2": ("junction", 33000), "3": ("mem", 54000)},
         "power1_average", 14000000),
        ("0000:07:00.0", 3, 30992084992, 34208743424,
         {"1": ("edge", 27000), "2": ("junction", 28000), "3": ("mem", 28000)},
         "power1_average", 13000000),
        ("0000:12:00.0", 0, 19447808, 536870912,
         {"1": ("edge", 36000)}, "power1_input", 5000000),
    ), start=8):
        dev = root / "bus/pci/devices" / bdf
        dev.mkdir(parents=True)
        os.symlink(driver, dev / "driver")
        _write(dev / "vendor", "0x1002\n")
        _write(dev / "gpu_busy_percent", f"{util}\n")
        _write(dev / "mem_info_vram_used", f"{used}\n")
        _write(dev / "mem_info_vram_total", f"{total}\n")
        _write(dev / "mem_busy_percent", f"{util}\n")
        hw = dev / ("hwmon/hwmon" + str(hwmon_idx))
        for idx, (label, value) in temps.items():
            _write(hw / f"temp{idx}_label", label + "\n")
            _write(hw / f"temp{idx}_input", f"{value}\n")
        _write(hw / power_file, f"{power}\n")
    cpu = root / "class/hwmon/hwmon4"
    _write(cpu / "name", "k10temp\n")
    _write(cpu / "temp1_label", "Tctl\n")
    _write(cpu / "temp1_input", "39625\n")
    _write(cpu / "temp3_label", "Tccd1\n")
    _write(cpu / "temp3_input", "32875\n")
    other = root / "class/hwmon/hwmon7"
    _write(other / "name", "nvme\n")
    _write(other / "temp1_label", "Composite\n")
    _write(other / "temp1_input", "40000\n")


class RocmParserTests(unittest.TestCase):
    def test_plan_fixture_parses_ids_units_and_order(self):
        chips, warnings = L.parse_rocm_csv(PLAN_CSV)
        self.assertEqual(warnings, [])
        self.assertEqual([c["chip"] for c in chips],
                         ["rocm-smi:card0", "rocm-smi:card1", "rocm-smi:card2"])
        self.assertAlmostEqual(chips[0]["mem_used_mb"], 71.234375)
        self.assertEqual(chips[0]["mem_total_mb"], 16304.0)
        self.assertEqual(chips[0]["core_pct"], 0.0)

    def test_showbus_and_showtemp_headers_parse_by_name_in_any_order(self):
        chips, warnings = L.parse_rocm_csv(SHOWTEMP_CSV)
        self.assertEqual(warnings, [])
        self.assertEqual([c["chip"] for c in chips],
                         ["0000:03:00.0", "0000:07:00.0", "0000:12:00.0"])
        self.assertEqual(chips[0]["temp_c"], 33.0)
        self.assertEqual(chips[0]["temp_edge_c"], 33.0)
        self.assertEqual(chips[0]["temp_junction_c"], 33.0)
        self.assertEqual(chips[0]["temp_mem_c"], 54.0)
        self.assertEqual(chips[0]["temperatures_c"],
                         {"edge": 33.0, "junction": 33.0, "mem": 54.0})
        self.assertIsNone(chips[2]["temp_junction_c"])
        self.assertIsNone(chips[2]["temp_mem_c"])
        self.assertEqual(chips[2]["temp_c"], 36.0)
        reordered = """device,PCI Bus,VRAM Total Used Memory (B),GPU use (%),VRAM Total Memory (B),Temperature (Sensor memory) (C),Temperature (Sensor edge) (C),Temperature (Sensor junction) (C)
card0,0000:03:00.0,74694656,0,17095983104,54.0,33.0,33.0
"""
        chips2, _ = L.parse_rocm_csv(reordered)
        self.assertEqual(chips2, [chips[0]])

    def test_bad_values_are_null_with_warnings_and_good_fields_survive(self):
        text = """device,GPU use (%),PCI Bus,VRAM Total Memory (B),VRAM Total Used Memory (B),Temperature (Sensor edge) (C)
card0,101,0000:03:00.0,17095983104,18000000000,33.0
card1,N/A,0000:07:00.0,34208743424,59949056,NaN
card0,0,0000:03:00.0,17095983104,74694656,33.0
"""
        chips, warnings = L.parse_rocm_csv(text)
        self.assertEqual(len(chips), 2)
        self.assertIsNone(chips[0]["core_pct"])
        self.assertIsNone(chips[0]["mem_used_mb"])
        self.assertEqual(chips[0]["mem_total_mb"], 16304.0)
        self.assertEqual(chips[0]["temp_edge_c"], 33.0)
        self.assertIsNone(chips[1]["temp_edge_c"])
        self.assertIsNone(chips[1]["core_pct"])
        self.assertIsNone(chips[1]["temp_junction_c"])
        self.assertTrue(any("util" in w.lower() for w in warnings))
        self.assertTrue(any("exceed" in w.lower() or "used" in w.lower() for w in warnings))
        self.assertTrue(any("duplicate" in w.lower() for w in warnings))

    def test_invalid_headers_and_empty_rows_fail_explicitly(self):
        with self.assertRaises(ValueError):
            L.parse_rocm_csv("device,GPU use (%)\ncard0,0\n")
        with self.assertRaises(ValueError):
            L.parse_rocm_csv("device,GPU use (%),VRAM Total Memory (B),VRAM Total Used Memory (B)\n")

    def test_probe_nonzero_exit_is_nonfatal_and_not_success(self):
        prober = L.NPUProber(None, sysfs_root="/nonexistent")
        prober.backend = "rocm"
        result = type("R", (), {"returncode": 1, "stdout": PLAN_CSV,
                                "stderr": "warning: low power"})()
        with patch.object(L.subprocess, "run", return_value=result):
            self.assertIsNone(prober.probe())
        self.assertIn("exit 1", prober._err or "")


class SysfsAndCpuTests(unittest.TestCase):
    def test_fake_sysfs_discovers_gpus_by_bdf_and_temperatures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fake_sysfs(root)
            with patch.object(L.shutil, "which", return_value=None):
                prober = L.NPUProber(None, sysfs_root=str(root))
            self.assertEqual(prober.backend, "amdgpu_sysfs")
            chips = prober.probe()
            self.assertEqual([c["chip"] for c in chips],
                             ["0000:03:00.0", "0000:07:00.0", "0000:12:00.0"])
            self.assertEqual([c["collector"] for c in chips], ["amdgpu_sysfs"] * 3)
            self.assertAlmostEqual(chips[0]["mem_total_mb"], 16304.0)
            self.assertAlmostEqual(chips[1]["mem_total_mb"], 32624.0)
            self.assertEqual(chips[0]["temperatures_c"],
                             {"edge": 33.0, "junction": 33.0, "mem": 54.0})
            self.assertEqual(chips[2]["temperatures_c"], {"edge": 36.0})
            self.assertAlmostEqual(chips[0]["power_w"], 14.0)
            self.assertEqual(chips[0]["power_source"], "power1_average")
            self.assertAlmostEqual(chips[2]["power_w"], 5.0)
            self.assertEqual(chips[2]["power_source"], "power1_input")
            cpu = prober.read_cpu_temperatures()
            self.assertEqual(cpu["source"], "hwmon:k10temp")
            self.assertEqual(cpu["sensors"], {"Tctl": 39.625, "Tccd1": 32.875})

    def test_partial_gpu_sensor_failure_keeps_other_readings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fake_sysfs(root)
            hw = root / "bus/pci/devices/0000:03:00.0/hwmon/hwmon8"
            (hw / "temp2_input").unlink()
            (root / "bus/pci/devices/0000:03:00.0/mem_busy_percent").unlink()
            with patch.object(L.shutil, "which", return_value=None):
                prober = L.NPUProber(None, sysfs_root=str(root))
            chips = prober.probe()
            self.assertEqual(len(chips), 3)
            self.assertEqual(chips[0]["temperatures_c"],
                             {"edge": 33.0, "mem": 54.0})
            self.assertIsNone(chips[0].get("mem_busy_pct"))


class AggregationReportTests(unittest.TestCase):
    def sample(self, temps, cpu_temps=None):
        return {
            "ts": 1.0,
            "npu": [{"chip": "0000:03:00.0", "kind": "gpu", "collector": "amdgpu_sysfs",
                     "core_pct": 10, "mem_used_mb": 2048, "mem_total_mb": 16304,
                     "power_w": 100, "temperatures_c": temps}],
            "cpu_temperatures_c": cpu_temps,
            "sys_cpu_pct": 20, "ram_used_gb": 4,
        }

    def test_temperature_aggregation_and_report_rows(self):
        cpu = {"source": "hwmon:k10temp",
               "sensors": {"Tctl": 39.5, "Tccd1": 32.0}}
        samples = [self.sample({"edge": 30.0, "junction": 31.0, "mem": 50.0}, cpu),
                   self.sample({"edge": 40.0, "junction": 45.0, "mem": 60.0}, cpu)]
        agg = L.aggregate_resources(samples, "amdgpu_sysfs")
        chip = agg["chips"][0]
        self.assertEqual(chip["temperatures_c"]["edge"]["avg"], 35.0)
        self.assertEqual(chip["temperatures_c"]["edge"]["min"], 30.0)
        self.assertEqual(chip["temperatures_c"]["edge"]["peak"], 40.0)
        self.assertEqual(chip["temperatures_c"]["edge"]["sample_count"], 2)
        self.assertEqual(chip["mem_total_gb"], 15.922)
        self.assertEqual(agg["cpu_temperatures_c"]["sensors"]["Tctl"]["peak"], 39.5)
        totals = L.compute_totals([])
        totals["resources_run"] = L.aggregate_run_resources([{"resources": agg}])
        run = {"config": {"model": "m", "backend": "api", "endpoint": "fake",
                          "repeat": 1, "max_tokens": None, "temperature": None},
               "host": {}, "started_at": "now", "totals": totals,
               "tasks": [{"id": "t", "suite": "smoke", "status": "pass",
                          "resources": agg}]}
        report = L.render_report_md(run)
        self.assertIn("GPU 0000:03:00.0 temp edge", report)
        self.assertIn("avg 35.0 °C", report)
        self.assertIn("min 30.0 °C", report)
        self.assertIn("peak 40.0 °C", report)
        self.assertIn("GPU 0000:03:00.0 temp mem", report)
        self.assertIn("CPU temp Tctl", report)
        self.assertIn("avg 39.5 °C", report)
        self.assertIn("CPU temp Tccd1", report)

    def test_missing_temperatures_render_unavailable_not_zero(self):
        samples = [self.sample({}, None)]
        agg = L.aggregate_resources(samples, "amdgpu_sysfs")
        totals = L.compute_totals([])
        totals["resources_run"] = L.aggregate_run_resources([{"resources": agg}])
        run = {"config": {"model": "m", "backend": "api", "endpoint": "fake",
                          "repeat": 1, "max_tokens": None, "temperature": None},
               "host": {}, "started_at": "now", "totals": totals,
               "tasks": [{"id": "t", "suite": "smoke", "status": "pass",
                          "resources": agg}]}
        report = L.render_report_md(run)
        self.assertIn("unavailable", report.lower())
        self.assertNotIn("0.0 °C", report)

    def test_report_labels_telemetry_not_accel(self):
        totals = L.compute_totals([])
        totals["resources_run"] = {"sample_count": 0, "chips": None}
        run = {"config": {"model": "m", "backend": "api", "endpoint": "fake",
                          "repeat": 1, "max_tokens": None, "temperature": None},
               "host": {"telemetry": "amdgpu_sysfs", "accelerator": "amdgpu_sysfs"},
               "started_at": "now", "totals": totals, "tasks": []}
        report = L.render_report_md(run)
        self.assertIn("telemetry: amdgpu_sysfs", report)
        self.assertNotIn("accel:", report)
        old = dict(run, host={"accelerator": "rocm"})
        self.assertIn("telemetry: rocm", L.render_report_md(old))

    def test_historic_run_without_chips_renders_unavailable(self):
        totals = L.compute_totals([])
        totals["resources_run"] = {"sample_count": 2, "chips": None}
        run = {"config": {"model": "m", "backend": "pi", "endpoint": "fake",
                          "repeat": 1, "max_tokens": None, "temperature": None},
               "host": {}, "started_at": "now", "totals": totals,
               "tasks": [{"id": "t", "suite": "smoke", "status": "pass",
                          "resources": {"sample_count": 2, "chips": None}}]}
        report = L.render_report_md(run)
        self.assertIn("unavailable", report.lower())


class SamplerStatusTests(unittest.TestCase):
    def test_stale_gpu_snapshot_is_not_reused_indefinitely(self):
        prober = type("P", (), {"backend": "rocm", "probe": lambda self: None,
                                  "read_cpu_temperatures": lambda self: None})()
        sampler = L.ResourceSampler(1.0, prober)
        sampler._latest_npu = [{"chip": "0000:03:00.0"}]
        with patch.object(L.time, "monotonic", return_value=100.0):
            sampler._latest_npu_at = 99.0
            self.assertEqual(sampler._fresh_gpu(), sampler._latest_npu)
            sampler._latest_npu_at = 0.0
            self.assertIsNone(sampler._fresh_gpu())
        self.assertTrue(any("stale" in w.lower() or "older" in w.lower()
                            for w in sampler.warnings))

    def test_local_metadata_reports_status_and_temperature_unavailable(self):
        prober = type("P", (), {"backend": "rocm", "container": None,
                                  "_err": None, "_warnings": [],
                                  "cpu_thermal_error": "no k10temp"})()
        sampler = L.ResourceSampler(1.0, prober)
        sampler.errors = ["rocm-smi exit 1"]
        resources = L.aggregate_resources([], "rocm")
        L._apply_resource_metadata(resources, sampler, prober, "", "rocm")
        self.assertEqual(resources["status"], "unavailable")
        self.assertEqual(resources["source"], "rocm")
        self.assertIn("rocm-smi exit 1", resources["error"])
        self.assertEqual(resources["cpu_temperature_status"], "unavailable")
        self.assertEqual(resources["cpu_temperature_error"], "no k10temp")


class ServingBackendTests(unittest.TestCase):
    def test_cli_accepts_long_and_short_flags_and_normalizes(self):
        with patch.dict(L.os.environ, {}, clear=False):
            L.os.environ.pop("LLMBENCH_SERVING_BACKEND", None)
            parser = L.build_parser()
            self.assertEqual(parser.parse_args(["run", "--serving-backend", "Vulkan"])
                             .serving_backend, "vulkan")
            self.assertEqual(parser.parse_args(["run", "-sbe", "HIP"])
                             .serving_backend, "hip")
            self.assertIsNone(parser.parse_args(["run"]).serving_backend)
            with self.assertRaises(SystemExit):
                parser.parse_args(["run", "--serving-backend", "not valid!"])

    def test_env_fallback(self):
        with patch.dict(L.os.environ, {"LLMBENCH_SERVING_BACKEND": "CUDA"}):
            self.assertEqual(L.build_parser().parse_args(["run"]).serving_backend, "cuda")
        with patch.dict(L.os.environ, {}, clear=False):
            L.os.environ.pop("LLMBENCH_SERVING_BACKEND", None)
            self.assertIsNone(L.build_parser().parse_args(["run"]).serving_backend)

    def test_report_and_compare_show_or_warn_on_serving_backend(self):
        totals = L.compute_totals([])
        totals["resources_run"] = {"sample_count": 0, "chips": None}
        run = {"config": {"model": "m", "backend": "api", "endpoint": "fake",
                          "repeat": 1, "max_tokens": None, "temperature": None,
                          "serving_backend": "vulkan"},
               "host": {"telemetry": "amdgpu_sysfs"}, "started_at": "now",
               "totals": totals, "tasks": []}
        report = L.render_report_md(run)
        self.assertIn("serving backend: vulkan", report)
        unset = dict(run, config={**run["config"], "serving_backend": None})
        self.assertNotIn("serving backend:", L.render_report_md(unset))
        base = {"workload": {"fingerprint": "f", "scoring_revision": 1, "tasks": {}},
                "tasks": [], "host": {}, "config": {"backend": "api"}}
        a = dict(base, config={**base["config"], "serving_backend": "vulkan"})
        b = dict(base, config={**base["config"], "serving_backend": "hip"})
        self.assertTrue(any("serving backend differs" in w
                            for w in L.comparison_warnings([("a", a), ("b", b)])))
        self.assertFalse(any("serving backend" in w
                             for w in L.comparison_warnings([("a", a), ("b", unset)])))


class VersionTests(unittest.TestCase):
    def test_version_bumped(self):
        self.assertEqual(L.VERSION, "0.6.0")


if __name__ == "__main__":
    unittest.main()
