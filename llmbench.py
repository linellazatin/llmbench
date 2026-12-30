#!/usr/bin/env python3
"""llmbench — non-interactive local-model benchmark harness.

Runs a deterministic, offline benchmark suite against a locally served model
through one of several backends (direct OpenAI-compatible API, `dsh`,
`codex`, `claude code`), recording per-task quality verdicts plus latency
(TTFT), throughput (tok/s), token consumption, and resource usage (NPU/GPU
HBM + core utilization, CPU, RAM, page cache, swap).

Outputs per run, under results/<run-id>/:
  run.json          machine-readable results (schema v1)
  report.md         human-readable report
  tasks/<id>.md     per-task prompt/response/verdict
  tasks/<id>.samples.jsonl  per-task resource samples

Python 3.10+ stdlib; pi tool benchmarks also use the bundled extension.
"""

from __future__ import annotations

import argparse
import ast
import csv
import fcntl
import hashlib
import http.client
import io
import json
import math
import operator
import os
import platform
import queue
import random
import re
import runpy
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

VERSION = "0.6.0"
SCHEMA = 1
SCORING_REVISION = 1  # bump when shared verifier semantics change
_CI95_METHOD = "repeat-means-student-t"

# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def percentile(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    values = sorted(values)
    k = (len(values) - 1) * p / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return values[int(k)]
    return values[f] + (values[c] - values[f]) * (k - f)


def stats(values: list[float]) -> dict:
    """mean/min/peak/p50/p95 for a list of numbers (zeros/empties ok)."""
    values = [v for v in values if v is not None]
    if not values:
        return {}
    return {
        "avg": round(statistics.fmean(values), 3),
        "min": round(min(values), 3),
        "peak": round(max(values), 3),
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
    }


def stats_ci95(values: list[float]) -> Optional[float]:
    """Student-t 95% CI half-width; df capped at 30 conservatively for larger n."""
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    # Two-sided 0.975 quantiles for df=1..30 (rounded to six decimals).
    critical = (12.706205, 4.302653, 3.182446, 2.776445, 2.570582,
                2.446912, 2.364624, 2.306004, 2.262157, 2.228139,
                2.200985, 2.178813, 2.160369, 2.144787, 2.131450,
                2.119905, 2.109816, 2.100922, 2.093024, 2.085963,
                2.079614, 2.073873, 2.068658, 2.063899, 2.059539,
                2.055529, 2.051831, 2.048407, 2.045230, 2.042272)
    t = critical[min(len(values) - 2, len(critical) - 1)]
    return round(t * statistics.stdev(values) / math.sqrt(len(values)), 3)


def repeat_ci95(results: list[dict], key: str) -> Optional[float]:
    """A fixed-workload CI, not uncertainty from differences between tasks.

    Require the same measured task set in every repeat. Any error, duplicate,
    missing metric, or missing repeat identity makes the interval unavailable.
    """
    groups: dict[int, dict[str, float]] = {}
    for r in results:
        rep, task_id, value = r.get("repeat"), r.get("task_id"), r.get(key)
        if (type(rep) is not int or rep < 0 or not task_id or value is None
                or r.get("status") not in ("pass", "fail")):
            return None
        group = groups.setdefault(rep, {})
        if task_id in group:
            return None
        group[task_id] = value
    if len(groups) < 2:
        return None
    expected = set(next(iter(groups.values())))
    if any(set(group) != expected for group in groups.values()):
        return None
    return stats_ci95([statistics.fmean(group.values()) for group in groups.values()])


def _recorded_ci95(totals: dict, metrics: dict, key: str) -> Optional[float]:
    # Never present legacy pooled-task intervals as repeatability estimates.
    return metrics.get(key + "_ci95") if totals.get("ci95_method") == _CI95_METHOD else None


def gb(mb: float) -> float:
    return round(mb / 1024.0, 3)


def fnum(x: Any, nd: int = 3) -> Optional[str]:
    return None if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
# host facts
# ---------------------------------------------------------------------------

def host_facts() -> dict:
    facts = {
        "hostname": platform.node(),
        "arch": platform.machine(),
        "os": platform.platform(),
        "cpu_cores": os.cpu_count(),
    }
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    facts["ram_total_gb"] = round(int(line.split()[1]) / 1048576.0, 1)
                    break
    except OSError:
        pass
    telemetry = NPUProber.detect_hint()
    facts["telemetry"] = telemetry
    # legacy name for existing consumers; report.md labels this as telemetry
    facts["accelerator"] = telemetry
    return facts


def cli_provenance(backend: str) -> "dict | None":
    """Version of the CLI executable a run will actually launch, captured
    before warmup so run metadata can separate a host upgrade from a model
    change. Only the pi backend has a host version to record today; other
    CLI backends return None. Resolution mirrors the child process: the
    first `pi` on the inherited PATH."""
    if backend != "pi":
        return None
    binary = shutil.which("pi")
    version = None
    if binary:
        try:
            out = subprocess.run([binary, "--version"], capture_output=True, encoding="utf-8", timeout=30)
            reported = out.stdout.strip()
            if out.returncode == 0 and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[\w.-]+)?(?:\+[\w.-]+)?", reported, re.ASCII):
                version = reported
        except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError):
            pass
    return {"binary": binary, "version": version}


# ---------------------------------------------------------------------------
# resource sampling
# ---------------------------------------------------------------------------

NPU_CHIP_RE = re.compile(
    r"^\|\s*(\d+)\s+\|\s*[0-9A-Fa-f:.]{4,}\s*\|\s*(\d+(?:\.\d+)?)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|\s*$"
)
NPU_DEV_RE = re.compile(
    r"^\|\s*(\d+)\s+\S+\s+\|\s*(\S+)\s+\|\s*([\d.]+)\s+(-?\d+)\s+"
)
BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$", re.I)
ROCM_TEMP_HEADERS = {
    "Temperature (Sensor edge) (C)": ("edge", "temp_edge_c"),
    "Temperature (Sensor junction) (C)": ("junction", "temp_junction_c"),
    "Temperature (Sensor memory) (C)": ("mem", "temp_mem_c"),
}
CPU_HWMON_DRIVERS = {"k10temp"}


def _sensor_number(raw: Any, *, minimum: float = 0.0,
                   maximum: Optional[float] = None) -> tuple[Optional[float], bool]:
    """Parse one optional sensor field. False means absent/N/A; True means malformed."""
    if raw is None:
        return None, False
    text = str(raw).strip()
    if not text or text.upper() in ("N/A", "NA"):
        return None, False
    try:
        value = float(text)
    except ValueError:
        return None, True
    if not math.isfinite(value) or value < minimum:
        return None, True
    if maximum is not None and value > maximum:
        return None, True
    return value, False


def _read_sysfs_value(path: Path, divisor: float = 1.0) -> Optional[float]:
    try:
        value = float(path.read_text().strip())
    except (OSError, ValueError):
        return None
    return value / divisor if math.isfinite(value) else None


def parse_rocm_csv(text: str) -> tuple[list[dict], list[str]]:
    """Normalize verified rocm-smi CSV output by header name.

    Returns (chips, bounded warnings). Raises ValueError for unsupported or
    empty producer frames. N/A/blank sensors become None; never zero.
    """
    warnings: list[str] = []

    def warn(message: str) -> None:
        if len(warnings) < 16 and message not in warnings:
            warnings.append(message)

    reader = csv.DictReader(io.StringIO((text or "").lstrip("\ufeff")))
    fields = reader.fieldnames or []
    required = {"device", "GPU use (%)", "VRAM Total Memory (B)",
                "VRAM Total Used Memory (B)"}
    if not required.issubset(fields):
        raise ValueError("unsupported rocm-smi CSV headers")
    if len(fields) != len(set(fields)):
        raise ValueError("ambiguous duplicate rocm-smi CSV headers")
    has_bus = "PCI Bus" in fields
    has_temps = {header: spec for header, spec in ROCM_TEMP_HEADERS.items()
                 if header in fields}
    chips: list[dict] = []
    seen: set[str] = set()
    for line_no, row in enumerate(reader, start=2):
        if None in row:
            warn(f"line {line_no}: extra CSV columns ignored")
        device = (row.get("device") or "").strip()
        if not device:
            continue
        if not re.fullmatch(r"(?:card)?\d+", device, re.I):
            warn(f"line {line_no}: unsupported device id {device!r}")
            continue
        pci = ""
        if has_bus:
            pci = (row.get("PCI Bus") or "").strip().lower()
            if pci and not BDF_RE.fullmatch(pci):
                warn(f"{device}: invalid PCI Bus {pci!r}")
                continue
        identity = pci or f"rocm-smi:{device}"
        if identity in seen:
            warn(f"duplicate device row {identity}; later row ignored")
            continue
        seen.add(identity)
        util, bad = _sensor_number(row.get("GPU use (%)"), minimum=0, maximum=100)
        if bad:
            warn(f"{identity}: invalid utilization excluded")
        total, bad = _sensor_number(row.get("VRAM Total Memory (B)"))
        if bad:
            warn(f"{identity}: invalid total VRAM excluded")
        used, bad = _sensor_number(row.get("VRAM Total Used Memory (B)"))
        if bad:
            warn(f"{identity}: invalid used VRAM excluded")
        if used is not None and total is not None and used > total:
            warn(f"{identity}: used VRAM exceeds total; used value excluded")
            used = None
        flat_temps: dict[str, Optional[float]] = {
            "temp_edge_c": None, "temp_junction_c": None, "temp_mem_c": None,
        }
        temps: dict[str, float] = {}
        for header, (label, flat_key) in has_temps.items():
            value, bad = _sensor_number(row.get(header))
            if bad:
                warn(f"{identity}: invalid {label} temperature excluded")
            flat_temps[flat_key] = value
            if value is not None:
                temps[label] = value
        chips.append({
            "chip": identity,
            "pci_addr": pci or None,
            "kind": "gpu",
            "vendor": "amd",
            "collector": "rocm_smi",
            "core_pct": util,
            "mem_used_mb": None if used is None else used / 2**20,
            "mem_total_mb": None if total is None else total / 2**20,
            **flat_temps,
            "temperatures_c": temps,
            "temp_c": flat_temps["temp_edge_c"],
        })
    if not chips:
        raise ValueError("no valid rocm-smi device rows")
    return chips, warnings


class NPUProber:
    """Detects and samples accelerators and host CPU thermal sensors.

    Local accelerator backends, in detection order:
      amdgpu_sysfs : Linux amdgpu PCI sysfs/hwmon (no external binary)
      nvidia       : nvidia-smi
      rocm         : rocm-smi fallback
      npu          : docker exec <container> npu-smi info
    """

    def __init__(self, container: Optional[str] = None, sysfs_root: str = "/sys"):
        self.backend: Optional[str] = None
        self.container: Optional[str] = container
        self.sysfs_root = Path(sysfs_root)
        self._err: Optional[str] = None
        self._warnings: list[str] = []
        self._amd_devices: list[dict] = []
        self._cpu_sensors: list[tuple[str, Path]] = []
        self.cpu_thermal_source: Optional[str] = None
        self.cpu_thermal_error: Optional[str] = None
        self._discover_cpu_thermal()
        self._detect()

    def _discover_cpu_thermal(self) -> None:
        hwmon_root = self.sysfs_root / "class/hwmon"
        if not hwmon_root.is_dir():
            self.cpu_thermal_error = "no /sys/class/hwmon directory"
            return
        for hw in sorted(hwmon_root.iterdir()):
            try:
                name = (hw / "name").read_text().strip()
            except OSError:
                continue
            if name not in CPU_HWMON_DRIVERS:
                continue
            sensors: list[tuple[str, Path]] = []
            for inp in sorted(hw.glob("temp*_input")):
                base = inp.name[:-6]
                label_path = hw / f"{base}_label"
                try:
                    label = label_path.read_text().strip()
                except OSError:
                    label = base
                if label:
                    sensors.append((label, inp))
            if sensors:
                self._cpu_sensors = sensors
                self.cpu_thermal_source = f"hwmon:{name}"
                self.cpu_thermal_error = None
                return
        self.cpu_thermal_error = "no verified CPU hwmon temperature sensor found"

    def read_cpu_temperatures(self) -> Optional[dict]:
        if not self._cpu_sensors:
            return None
        sensors: dict[str, float] = {}
        for label, path in self._cpu_sensors:
            value = _read_sysfs_value(path, 1000.0)
            if value is not None:
                sensors[label] = round(value, 3)
        if not sensors:
            return None
        return {"source": self.cpu_thermal_source, "sensors": sensors}

    def _discover_amd_gpus(self) -> list[dict]:
        devices_root = self.sysfs_root / "bus/pci/devices"
        if not devices_root.is_dir():
            return []
        out: list[dict] = []
        for dev in sorted(devices_root.iterdir()):
            if not BDF_RE.fullmatch(dev.name.lower()):
                continue
            try:
                if os.path.basename(os.path.realpath(dev / "driver")) != "amdgpu":
                    continue
            except OSError:
                continue
            vendor_path = dev / "vendor"
            if vendor_path.exists():
                try:
                    if vendor_path.read_text().strip().lower() not in ("0x1002", "1002"):
                        continue
                except OSError:
                    continue
            device_id = None
            try:
                device_id = (dev / "device").read_text().strip().lower() or None
            except OSError:
                pass
            if not all((dev / f).is_file() and os.access(dev / f, os.R_OK) for f in (
                    "gpu_busy_percent", "mem_info_vram_used", "mem_info_vram_total")):
                continue
            temps: dict[str, Path] = {}
            hwmon_root = dev / "hwmon"
            if hwmon_root.is_dir():
                for hw in sorted(hwmon_root.glob("hwmon*")):
                    for inp in sorted(hw.glob("temp*_input")):
                        base = inp.name[:-6]
                        try:
                            label = (hw / f"{base}_label").read_text().strip().lower()
                        except OSError:
                            label = base.lower()
                        if label:
                            temps[label] = inp
            power_path = None
            for name in ("power1_average", "power1_input"):
                for hw in sorted(hwmon_root.glob("hwmon*")):
                    candidate = hw / name
                    if candidate.is_file() and os.access(candidate, os.R_OK):
                        power_path = candidate
                        break
                if power_path is not None:
                    break
            out.append({
                "bdf": dev.name.lower(),
                "dev": dev,
                "device_id": device_id,
                "temps": temps,
                "power_path": power_path,
                "power_source": power_path.name if power_path is not None else None,
                "mem_busy_path": dev / "mem_busy_percent",
            })
        return out

    def _detect(self) -> None:
        self._amd_devices = self._discover_amd_gpus()
        if self._amd_devices:
            self.backend = "amdgpu_sysfs"
            return
        if shutil.which("nvidia-smi"):
            self.backend = "nvidia"
            return
        if shutil.which("rocm-smi"):
            self.backend = "rocm"
            return
        candidates = [self.container, os.environ.get("LLMBENCH_NPU_CONTAINER"), "qwen3.8"]
        if shutil.which("docker"):
            for c in candidates:
                if not c:
                    continue
                try:
                    r = subprocess.run(
                        ["docker", "exec", c, "npu-smi", "-v"],
                        capture_output=True, timeout=10, check=False,
                    )
                    if r.returncode == 0:
                        self.backend = "npu"
                        self.container = c
                        return
                except Exception:
                    continue
        self._err = "no accelerator sampler found (tried amdgpu sysfs, nvidia-smi, rocm-smi, docker npu-smi)"

    @staticmethod
    def detect_hint() -> str:
        p = NPUProber()
        if p.backend:
            return f"{p.backend} ({p.container})" if p.container else p.backend
        return "none"

    def _probe_amd_sysfs(self) -> Optional[list[dict]]:
        chips: list[dict] = []
        warnings: list[str] = []
        for device in self._amd_devices:
            dev = device["dev"]
            bdf = device["bdf"]
            util = _read_sysfs_value(dev / "gpu_busy_percent")
            if util is None or util > 100:
                if util is not None:
                    warnings.append(f"{bdf}: invalid utilization excluded")
                util = None
            used = _read_sysfs_value(dev / "mem_info_vram_used")
            total = _read_sysfs_value(dev / "mem_info_vram_total")
            if used is not None and total is not None and used > total:
                warnings.append(f"{bdf}: used VRAM exceeds total; used value excluded")
                used = None
            if util is None and used is None and total is None:
                warnings.append(f"{bdf}: no readable baseline telemetry; device skipped")
                continue
            temps: dict[str, float] = {}
            for label, path in sorted(device["temps"].items()):
                value = _read_sysfs_value(path, 1000.0)
                if value is not None:
                    temps[label] = round(value, 3)
            power_w = None
            power_source = None
            if device["power_path"] is not None:
                value = _read_sysfs_value(device["power_path"], 1_000_000.0)
                if value is not None:
                    power_w = round(value, 3)
                    power_source = device["power_source"]
            mem_busy = None
            if device["mem_busy_path"].is_file():
                mem_busy = _read_sysfs_value(device["mem_busy_path"])
                if mem_busy is not None and mem_busy > 100:
                    mem_busy = None
            chip = {
                "chip": bdf,
                "pci_addr": bdf,
                "kind": "gpu",
                "vendor": "amd",
                "device_id": device.get("device_id"),
                "collector": "amdgpu_sysfs",
                "core_pct": util,
                "mem_used_mb": None if used is None else used / 2**20,
                "mem_total_mb": None if total is None else total / 2**20,
                "power_w": power_w,
                "power_source": power_source,
                "temp_c": temps.get("edge"),
                "temp_edge_c": temps.get("edge"),
                "temp_junction_c": temps.get("junction"),
                "temp_mem_c": temps.get("mem"),
                "temperatures_c": temps,
            }
            if mem_busy is not None:
                chip["mem_busy_pct"] = mem_busy
            chips.append(chip)
        self._warnings = warnings[:16]
        if not chips:
            raise RuntimeError("no readable amdgpu sysfs devices")
        return chips

    def _probe_rocm(self) -> list[dict]:
        proc = subprocess.run(
            ["rocm-smi", "--showbus", "--showuse", "--showmeminfo", "vram",
             "--showtemp", "--csv"],
            capture_output=True, text=True, timeout=10, check=False)
        if proc.returncode != 0:
            detail = " ".join((proc.stderr or "").strip().split())[:200]
            raise RuntimeError(f"rocm-smi exit {proc.returncode}"
                               + (f": {detail}" if detail else ""))
        chips, warnings = parse_rocm_csv(proc.stdout)
        self._warnings = warnings
        return chips

    def probe(self) -> Optional[list[dict]]:
        """Return list of per-chip dicts or None on failure. Slow on NPU."""
        self._err = None
        self._warnings = []
        try:
            if self.backend == "amdgpu_sysfs":
                return self._probe_amd_sysfs()
            if self.backend == "nvidia":
                out = subprocess.run(
                    ["nvidia-smi",
                     "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=6, check=False).stdout
                chips = []
                for line in out.strip().splitlines():
                    idx, util, used, total = (x.strip() for x in line.split(","))
                    chips.append({"chip": int(idx), "core_pct": float(util),
                                  "mem_used_mb": float(used), "mem_total_mb": float(total)})
                if not chips:
                    self._err = "nvidia-smi returned no devices"
                    return None
                return chips
            if self.backend == "npu":
                out = subprocess.run(
                    ["docker", "exec", self.container, "npu-smi", "info"],
                    capture_output=True, text=True, timeout=30, check=False).stdout
                chips = []
                dev_by_npu: dict[int, dict] = {}
                cur_npu: Optional[int] = None
                for line in out.splitlines():
                    m = NPU_DEV_RE.match(line.strip())
                    if m:
                        cur_npu = int(m.group(1))
                        dev_by_npu[cur_npu] = {"health": m.group(2),
                                               "power_w": float(m.group(3)),
                                               "temp_c": int(m.group(4))}
                        continue
                    m = NPU_CHIP_RE.match(line.strip())
                    if m:
                        # group(1) on this line is the physical-chip index (always 0);
                        # the NPU id comes from the device line above it
                        npu = cur_npu if cur_npu is not None else int(m.group(1))
                        d = dev_by_npu.get(npu, {})
                        chips.append({
                            "chip": npu,
                            "kind": "npu",
                            "core_pct": float(m.group(2)),
                            "mem_used_mb": float(m.group(3)),
                            "mem_total_mb": float(m.group(4)),
                            "power_w": d.get("power_w"),
                            "temp_c": d.get("temp_c"),
                            "health": d.get("health"),
                        })
                if not chips:
                    self._err = "npu-smi returned no devices"
                    return None
                return chips
            if self.backend == "rocm":
                return self._probe_rocm()
        except Exception as e:  # noqa: BLE001
            self._err = f"{type(e).__name__}: {e}"
            return None
        return None

    @staticmethod
    def _parse_rocm(out: str) -> Optional[list[dict]]:
        try:
            chips, _ = parse_rocm_csv(out)
            return chips
        except (ValueError, TypeError):
            return None


def read_meminfo() -> dict:
    out: dict[str, float] = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key = line.split(":")[0]
                if key in ("MemTotal", "MemAvailable", "Cached", "SReclaimable",
                           "SwapTotal", "SwapFree"):
                    out[key] = int(line.split()[1])  # kB
    except OSError:
        pass
    if not out:
        return {}
    kb2gb = lambda v: v / 1048576.0  # noqa: E731
    out["ram_used_gb"] = round(kb2gb(out.get("MemTotal", 0) - out.get("MemAvailable", 0)), 3)
    out["ram_total_gb"] = round(kb2gb(out.get("MemTotal", 0)), 3)
    out["page_cache_gb"] = round(kb2gb(out.get("Cached", 0) + out.get("SReclaimable", 0)), 3)
    out["swap_used_gb"] = round(kb2gb(out.get("SwapTotal", 0) - out.get("SwapFree", 0)), 3)
    out["swap_total_gb"] = round(kb2gb(out.get("SwapTotal", 0)), 3)
    return out


class _ProcTree:
    """CPU% + RSS of a root process and its descendants (Linux /proc).

    With root_pid set, only the process subtree is counted; the root can be
    attached later via the constructor (the sampler creates it once the
    backend has spawned its process).
    """

    def __init__(self, root_pid: Optional[int] = None):
        self.hz = os.sysconf("SC_CLK_TCK")
        self.root_pid = root_pid
        self._last_ticks: Optional[float] = None
        self._last_t: Optional[float] = None

    def _scan(self) -> tuple[float, int, list[int]]:
        pids_of: dict[int, int] = {}   # pid -> ppid
        ticks_of: dict[int, float] = {}
        rss_of: dict[int, int] = {}
        try:
            entries = [e for e in os.listdir("/proc") if e.isdigit()]
        except OSError:
            return 0.0, 0, []
        for pid in entries:
            path = f"/proc/{pid}"
            try:
                with open(f"{path}/stat", "rb") as f:
                    data = f.read()
            except OSError:
                continue
            rest = data.rsplit(b")", 1)
            if len(rest) != 2:
                continue
            parts = rest[1].split()
            if len(parts) < 13:
                continue
            try:
                ppid = int(parts[1])
                ticks = (int(parts[11]) + int(parts[12])) / self.hz
            except ValueError:
                continue
            pids_of[int(pid)] = ppid
            ticks_of[int(pid)] = ticks
            try:
                with open(f"{path}/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            rss_of[int(pid)] = int(line.split()[1])
                            break
            except OSError:
                pass
        if self.root_pid is None:
            return sum(ticks_of.values()), sum(rss_of.values()), list(ticks_of)
        # walk the subtree from the root
        children: dict[int, list[int]] = {}
        for pid, ppid in pids_of.items():
            children.setdefault(ppid, []).append(pid)
        total_ticks, total_rss, seen = 0.0, 0, []
        stack = [self.root_pid]
        while stack:
            pid = stack.pop()
            if pid not in ticks_of:
                continue
            total_ticks += ticks_of[pid]
            total_rss += rss_of.get(pid, 0)
            seen.append(pid)
            stack.extend(children.get(pid, []))
        return total_ticks, total_rss, seen

    def sample(self) -> Optional[dict]:
        ticks, rss_kb, _pids = self._scan()
        t = time.monotonic()
        if self._last_ticks is None or self._last_t is None:
            self._last_ticks, self._last_t = ticks, t
            return None
        dt = t - self._last_t
        if dt <= 0:
            return None
        cpu_pct = max(0.0, 100.0 * (ticks - self._last_ticks) / dt)
        out = {"cpu_pct": round(cpu_pct, 2), "rss_mb": round(rss_kb / 1024.0, 1)}
        self._last_ticks, self._last_t = ticks, t
        return out


class ResourceSampler:
    """Background sampler: NPU (slow prober thread) + system /proc (fast loop)."""

    def __init__(self, interval: float, prober: Optional[NPUProber] = None):
        self.interval = max(0.2, interval)
        self.prober = prober or NPUProber()
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._latest_npu: Optional[list[dict]] = None
        self._latest_npu_at: Optional[float] = None
        self._tree: Optional[_ProcTree] = None
        self._sys_last: Optional[tuple[int, int]] = None
        self._threads: list[threading.Thread] = []
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.gpu_snapshots = 0
        self.last_gpu_success_at: Optional[str] = None
        self._stale_warned = False

    def set_root(self, pid: int) -> None:
        """Attach the CLI process tree to sample (called right after spawn)."""
        self._tree = _ProcTree(pid)

    # -- NPU prober thread ---------------------------------------------------
    def _npu_loop(self) -> None:
        while not self._stop.is_set():
            reading = self.prober.probe()
            if reading is not None:
                self._latest_npu = reading
                self._latest_npu_at = time.monotonic()
                self.gpu_snapshots += 1
                self.last_gpu_success_at = now_iso()
                for warning in getattr(self.prober, "_warnings", None) or []:
                    if warning not in self.warnings and len(self.warnings) < 16:
                        self.warnings.append(warning)
            else:
                err = getattr(self.prober, "_err", None)
                if err and err not in self.errors and len(self.errors) < 16:
                    self.errors.append(err)
            self._stop.wait(max(0.5, self.interval * 0.6))

    # -- system CPU ----------------------------------------------------------
    def _sys_cpu(self) -> Optional[float]:
        try:
            with open("/proc/stat") as f:
                line = f.readline()
        except OSError:
            return None
        parts = line.split()
        if len(parts) < 5 or parts[0] != "cpu":
            return None
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + vals[4]
        total = sum(vals)
        if self._sys_last is None:
            self._sys_last = (total, idle)
            return None
        dtotal, didle = total - self._sys_last[0], idle - self._sys_last[1]
        self._sys_last = (total, idle)
        if dtotal <= 0:
            return None
        return 100.0 * (dtotal - didle) / dtotal

    def _fresh_gpu(self) -> Optional[list[dict]]:
        if self._latest_npu is None:
            return None
        if self._latest_npu_at is None:
            return None
        bound = max(5.0, self.interval * 3.0)
        if time.monotonic() - self._latest_npu_at > bound:
            if not self._stale_warned and len(self.warnings) < 16:
                self.warnings.append(
                    f"GPU telemetry older than {bound:g}s; stale snapshot not attached")
                self._stale_warned = True
            return None
        return self._latest_npu

    def _cpu_temperatures(self) -> Optional[dict]:
        reader = getattr(self.prober, "read_cpu_temperatures", None)
        if not callable(reader):
            return None
        try:
            return reader()
        except Exception as e:  # noqa: BLE001 — telemetry must not break sampling
            msg = f"CPU temperature reader: {type(e).__name__}: {e}"
            if msg not in self.errors and len(self.errors) < 16:
                self.errors.append(msg)
            return None

    # -- main loop -------------------------------------------------------------
    def _sample_once(self) -> Optional[dict]:
        mem = read_meminfo()
        if not mem:
            return None
        s: dict[str, Any] = {
            "ts": time.time(),
            "npu": self._fresh_gpu(),
            "cpu_temperatures_c": self._cpu_temperatures(),
            "ram_used_gb": mem.get("ram_used_gb"),
            "ram_total_gb": mem.get("ram_total_gb"),
            "page_cache_gb": mem.get("page_cache_gb"),
            "swap_used_gb": mem.get("swap_used_gb"),
            "swap_total_gb": mem.get("swap_total_gb"),
            "sys_cpu_pct": self._sys_cpu(),
        }
        if self._tree is not None:
            tr = self._tree.sample()
            if tr:
                s.update(tr)
        return s

    def _loop(self) -> None:
        # prime system-CPU and proc-tree baselines
        self._sys_cpu()
        if self._tree is not None:
            self._tree.sample()
        next_t = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= next_t:
                s = self._sample_once()
                if s:
                    self.samples.append(s)
                next_t = now + self.interval
            self._stop.wait(min(0.1, max(0.005, next_t - time.monotonic())))

    def start(self) -> None:
        if self.prober.backend:
            th = threading.Thread(target=self._npu_loop, daemon=True)
            th.start()
            self._threads.append(th)
        th = threading.Thread(target=self._loop, daemon=True)
        th.start()
        self._threads.append(th)

    def stop(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=35)


def lgt_address(value: str) -> str:
    match = re.fullmatch(r"(?:\[[0-9a-fA-F:]+\]|[A-Za-z0-9.-]+):(\d+)", value)
    if not match or not 1 <= int(match.group(1)) <= 65535:
        raise argparse.ArgumentTypeError("expected wrapper host:port")
    return value


def serving_backend(value: str) -> str:
    """Normalize an explicit model-server backend token."""
    normalized = value.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._+-]{0,31}", normalized):
        raise argparse.ArgumentTypeError(
            "expected a short lowercase token such as vulkan, hip, cuda, metal, cpu")
    return normalized


class RemoteResourceSampler(ResourceSampler):
    """Read independently cached host snapshots from a configured wrapper."""

    def __init__(self, interval: float, address: str):
        self.interval = max(0.2, interval)
        self.address = lgt_address(address)
        self.samples = []
        self._stop = threading.Event()
        self._threads = []
        self._tree = None
        self._sys_last = None
        self._last_snapshot = None
        self._seen_snapshots = set()
        self.error = None
        self.errors = []

    def set_root(self, pid: int) -> None:
        pass  # the local CLI process is not the remote model host

    def _sys_cpu(self) -> Optional[float]:
        return None  # do not read the client host for a remote sample

    def _get(self, path: str) -> dict:
        conn = http.client.HTTPConnection(self.address, timeout=1)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            data = response.read(1048577)
            if len(data) > 1048576:
                raise ValueError("snapshot too large")
            value = json.loads(data)
            if not isinstance(value, dict):
                raise ValueError("invalid snapshot")
            return value
        finally:
            conn.close()

    def _sample_once(self) -> Optional[dict]:
        try:
            health = self._get("/health")
            age = health.get("snapshotAge")
            if (health.get("collector") != "running" or health.get("error")
                    or type(age) not in (int, float)
                    or not math.isfinite(age) or age < 0 or age > max(5, self.interval * 3)):
                raise ValueError("collector unhealthy or snapshot stale")
            data = self._get("/stats")
            stamp = data.get("updatedAt")
            if not isinstance(stamp, str):
                raise ValueError("missing snapshot timestamp")
            parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("snapshot timestamp lacks timezone")
            if self._last_snapshot is not None and parsed < self._last_snapshot:
                self._last_snapshot = parsed
                raise ValueError("snapshot timestamp moved backwards; rebaselining")
            if parsed in self._seen_snapshots or parsed == self._last_snapshot:
                return None
            self._last_snapshot = parsed
            self._seen_snapshots.add(parsed)
            def number(obj, key):
                v = obj.get(key) if isinstance(obj, dict) else None
                return v if type(v) in (int, float) and math.isfinite(v) and v >= 0 else None
            cpu, mem = data.get("cpu") or {}, data.get("memory") or {}
            total, free = number(mem, "total"), number(mem, "free")
            used = (total - free) / 1024 if total and free is not None and free <= total else None
            swap = number(mem, "swap_used")
            cached = number(mem, "cached")
            chips = []
            for i, gpu in enumerate(data.get("gpu") or []):
                if not isinstance(gpu, dict):
                    continue
                chips.append({"chip": str(gpu.get("pci_addr") or gpu.get("backend_dev") or i),
                              "core_pct": number(gpu, "util"), "mem_used_mb": number(gpu, "vram_used"),
                              "power_w": number(gpu, "power")})
            self.error = None
            return {"ts": time.time(), "snapshot_at": stamp, "npu": chips,
                    "sys_cpu_pct": number(cpu, "util"), "ram_used_gb": used,
                    "ram_total_gb": total / 1024 if total else None,
                    "page_cache_gb": None, "file_cache_gb": cached / 1024 if cached is not None else None,
                    "swap_used_gb": swap / 1024 if swap is not None else None}
        except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException) as e:
            self.error = f"remote resource sampler: {type(e).__name__}: {e}"
            if self.error not in self.errors:
                self.errors.append(self.error)
            return None

    def start(self) -> None:
        th = threading.Thread(target=self._loop, daemon=True)
        th.start()
        self._threads.append(th)


def _chip_sort_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, (int, float)):
        return (0, value)
    return (1, str(value))


def _temperature_sensor_stats(values: list[float]) -> dict:
    d = stats(values)
    if d:
        d["sample_count"] = len(values)
    return d


def aggregate_resources(samples: list[dict], accelerator: str = "none") -> dict:
    """Reduce raw samples to mean/peak aggregates (GB, %, MB, °C)."""
    if not samples:
        return {"sample_count": 0}
    npu_by_chip: dict[Any, dict] = {}
    chip_info: dict[Any, dict] = {}
    for s in samples:
        for chip in s.get("npu") or []:
            chip_id = chip.get("chip")
            d = npu_by_chip.setdefault(chip_id, {
                "core_pct": [], "mem_used_mb": [], "mem_total_mb": [],
                "power_w": [], "temp_c": [], "temperatures": {},
            })
            info = chip_info.setdefault(chip_id, {})
            for key in ("kind", "pci_addr", "vendor", "device_id", "collector", "power_source"):
                if chip.get(key) is not None and key not in info:
                    info[key] = chip[key]
            if chip.get("core_pct") is not None:
                d["core_pct"].append(chip["core_pct"])
            if chip.get("mem_used_mb") is not None:
                d["mem_used_mb"].append(chip["mem_used_mb"])
            if chip.get("mem_total_mb") is not None:
                d["mem_total_mb"].append(chip["mem_total_mb"])
            if chip.get("power_w") is not None:
                d["power_w"].append(chip["power_w"])
            temps = chip.get("temperatures_c") or {}
            if isinstance(temps, dict) and temps:
                for label, value in temps.items():
                    if value is not None:
                        d["temperatures"].setdefault(str(label), []).append(value)
            else:
                for label, key in (("edge", "temp_edge_c"),
                                   ("junction", "temp_junction_c"),
                                   ("mem", "temp_mem_c")):
                    if chip.get(key) is not None:
                        d["temperatures"].setdefault(label, []).append(chip[key])
            temp_c = chip.get("temp_c")
            if temp_c is None:
                temp_c = (temps.get("edge") if isinstance(temps, dict) else None)
            if temp_c is None:
                temp_c = chip.get("temp_edge_c")
            if temp_c is not None:
                d["temp_c"].append(temp_c)
    chips_out = []
    for chip_id in sorted(npu_by_chip, key=_chip_sort_key):
        d = npu_by_chip[chip_id]
        temps_out = {label: _temperature_sensor_stats(vals)
                     for label, vals in sorted(d["temperatures"].items()) if vals}
        chip_out: dict[str, Any] = {
            "chip": chip_id,
            **chip_info.get(chip_id, {}),
            "core_pct": stats(d["core_pct"]),
            "mem_used_gb": {k: gb(v) for k, v in stats(d["mem_used_mb"]).items()},
            "power_w": stats(d["power_w"]),
            "temp_c": stats(d["temp_c"]),
            "temperatures_c": temps_out,
            "sample_count": max(len(d["core_pct"]), len(d["mem_used_mb"]),
                                len(d["temp_c"])),
            "sample_counts": {"core_pct": len(d["core_pct"]),
                              "mem_used_gb": len(d["mem_used_mb"]),
                              "power_w": len(d["power_w"]),
                              "temp_c": len(d["temp_c"])},
        }
        if d["mem_total_mb"]:
            chip_out["mem_total_gb"] = gb(max(d["mem_total_mb"]))
        chips_out.append(chip_out)

    cpu_sources: set[str] = set()
    cpu_series: dict[str, list[float]] = {}
    for s in samples:
        cpu = s.get("cpu_temperatures_c")
        if not isinstance(cpu, dict):
            continue
        if cpu.get("source"):
            cpu_sources.add(str(cpu["source"]))
        for label, value in (cpu.get("sensors") or {}).items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                cpu_series.setdefault(str(label), []).append(float(value))
    cpu_temps = None
    if cpu_series:
        cpu_temps = {
            "source": ", ".join(sorted(cpu_sources)) or None,
            "sensors": {label: _temperature_sensor_stats(vals)
                        for label, vals in sorted(cpu_series.items()) if vals},
        }

    agg = {
        "sample_count": len(samples),
        "sample_counts": {key: sum(s.get(key) is not None for s in samples)
                          for key in ("sys_cpu_pct", "ram_used_gb", "page_cache_gb",
                                      "file_cache_gb", "swap_used_gb")},
        "accelerator": accelerator,
        "chips": chips_out or None,
        "cpu_temperatures_c": cpu_temps,
        "sys_cpu_pct": stats([s.get("sys_cpu_pct") for s in samples]),
        "ram_used_gb": stats([s.get("ram_used_gb") for s in samples]),
        "ram_total_gb": (samples[0].get("ram_total_gb") if samples else None),
        "page_cache_gb": stats([s.get("page_cache_gb") for s in samples]),
        "file_cache_gb": stats([s.get("file_cache_gb") for s in samples]),
        "swap_used_gb": stats([s.get("swap_used_gb") for s in samples]),
        "proc_cpu_pct": stats([s.get("cpu_pct") for s in samples if s.get("cpu_pct") is not None]),
        "proc_rss_mb": stats([s.get("rss_mb") for s in samples if s.get("rss_mb") is not None]),
    }
    return agg


def aggregate_run_resources(task_results: list[dict]) -> dict:
    """Merge task summaries: sample-weighted means and actual extrema.

    Older runs have only task-level sample counts; use those as weights when
    per-metric counts are unavailable. Percentiles cannot be merged from summaries.
    """
    resources = [(r.get("resources") or {}) for r in task_results]

    def merge_pairs(values: list[tuple[dict, int]]) -> tuple[dict, int]:
        if not values:
            return {}, 0
        total = sum(n for _, n in values)
        if total <= 0:
            return {}, 0
        return {"avg": round(sum(d["avg"] * n for d, n in values) / total, 3),
                "min": min(d["min"] for d, _ in values),
                "peak": max(d["peak"] for d, _ in values)}, total

    def merge(entries: list[tuple[dict, int]], key: str) -> dict:
        values = []
        for entry, fallback_count in entries:
            d = entry.get(key) or {}
            count = entry.get("sample_counts", {}).get(key, fallback_count)
            if d.get("avg") is not None and count > 0:
                values.append((d, count))
        return merge_pairs(values)[0]

    by_chip: dict[Any, list[tuple[dict, int]]] = {}
    for res in resources:
        for chip in res.get("chips") or []:
            by_chip.setdefault(chip["chip"], []).append(
                (chip, res.get("sample_count", 1)))
    chips = []
    for chip_id in sorted(by_chip, key=_chip_sort_key):
        entries = by_chip[chip_id]
        chip_out: dict[str, Any] = {
            "chip": chip_id,
            **{key: merge(entries, key)
               for key in ("core_pct", "mem_used_gb", "power_w", "temp_c")},
        }
        counts = {}
        for key in ("core_pct", "mem_used_gb", "power_w", "temp_c"):
            counts[key] = sum(
                int((entry.get("sample_counts") or {}).get(key, fallback_count) or 0)
                for entry, fallback_count in entries if entry.get(key))
        chip_out["sample_counts"] = counts
        for meta in ("kind", "pci_addr", "vendor", "device_id", "collector", "power_source"):
            for entry, _ in entries:
                if entry.get(meta) is not None:
                    chip_out[meta] = entry[meta]
                    break
        totals = [entry.get("mem_total_gb") for entry, _ in entries
                  if entry.get("mem_total_gb") is not None]
        if totals:
            chip_out["mem_total_gb"] = max(totals)
        labels: set[str] = set()
        for entry, _ in entries:
            labels.update((entry.get("temperatures_c") or {}).keys())
        temps = {}
        for label in sorted(labels):
            values = []
            for entry, fallback_count in entries:
                d = (entry.get("temperatures_c") or {}).get(label) or {}
                count = d.get("sample_count")
                if not isinstance(count, (int, float)) or count <= 0:
                    count = (entry.get("sample_counts") or {}).get("temp_c", fallback_count)
                if d.get("avg") is not None and count > 0:
                    values.append((d, int(count)))
            merged, count = merge_pairs(values)
            if merged:
                merged["sample_count"] = count
                temps[label] = merged
        if not temps and chip_out.get("temp_c"):
            count = counts.get("temp_c") or sum(fallback for _, fallback in entries)
            legacy = dict(chip_out["temp_c"])
            legacy["sample_count"] = count
            temps["temp"] = legacy
        chip_out["temperatures_c"] = temps
        chips.append(chip_out)

    cpu_sources: set[str] = set()
    cpu_series: dict[str, list[tuple[dict, int]]] = {}
    for res in resources:
        cpu = res.get("cpu_temperatures_c")
        if not isinstance(cpu, dict):
            continue
        if cpu.get("source"):
            cpu_sources.add(str(cpu["source"]))
        for label, d in (cpu.get("sensors") or {}).items():
            if not isinstance(d, dict) or d.get("avg") is None:
                continue
            count = d.get("sample_count") or res.get("sample_count", 1)
            if count > 0:
                cpu_series.setdefault(str(label), []).append((d, int(count)))
    cpu_temps = None
    if cpu_series:
        sensors = {}
        for label in sorted(cpu_series):
            merged, count = merge_pairs(cpu_series[label])
            if merged:
                merged["sample_count"] = count
                sensors[label] = merged
        if sensors:
            cpu_temps = {"source": ", ".join(sorted(cpu_sources)) or None,
                         "sensors": sensors}

    core = [c["core_pct"]["avg"] for c in chips if c["core_pct"]]
    hbm = [c["mem_used_gb"]["peak"] for c in chips if c["mem_used_gb"]]
    entries = [(res, res.get("sample_count", 1)) for res in resources]
    return {"chip_count": len(chips) or None, "chips": chips or None,
            "cpu_temperatures_c": cpu_temps,
            "chip_core_pct_avg": round(statistics.fmean(core), 2) if core else None,
            "chip_hbm_used_peak_gb": max(hbm) if hbm else None,
            **{key: merge(entries, key) for key in (
                "sys_cpu_pct", "ram_used_gb", "page_cache_gb", "file_cache_gb", "swap_used_gb")}}


def _message_list(value: Any, limit: int = 16) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item)
        if text and text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _apply_resource_metadata(resources: dict, sampler: Any, prober: Any,
                             remote: str, source: str) -> None:
    """Attach explicit collector status, source, coverage and diagnostics."""
    errors = _message_list(getattr(sampler, "errors", None))
    warnings = _message_list(getattr(sampler, "warnings", None))
    if prober is not None and getattr(prober, "backend", None):
        err = getattr(prober, "_err", None)
        if isinstance(err, str) and err and err not in errors:
            errors.append(err)
        for warning in _message_list(getattr(prober, "_warnings", None)):
            if warning not in warnings and len(warnings) < 16:
                warnings.append(warning)
    if errors:
        resources["error"] = "; ".join(errors[:16])
    if warnings:
        resources["warnings"] = warnings[:16]
    resources.setdefault("source", source)
    chips = resources.get("chips")
    has_chips = bool(chips)
    has_errors = bool(resources.get("error"))
    backend = getattr(prober, "backend", None) if prober is not None else None
    if has_chips and has_errors:
        status = "partial"
    elif has_chips:
        status = "ok"
    elif has_errors:
        status = "unavailable"
    elif remote:
        status = "ok" if resources.get("sample_count", 0) else "unavailable"
    elif backend:
        status = "unavailable"
    else:
        status = "disabled"
    resources["status"] = status
    snapshots = getattr(sampler, "gpu_snapshots", None)
    if isinstance(snapshots, int):
        resources["gpu_snapshots"] = snapshots
    last_success = getattr(sampler, "last_gpu_success_at", None)
    if isinstance(last_success, str):
        resources["last_gpu_success_at"] = last_success
    resources["cpu_temperature_status"] = (
        "ok" if resources.get("cpu_temperatures_c") else "unavailable")
    cpu_err = getattr(prober, "cpu_thermal_error", None) if prober is not None else None
    if isinstance(cpu_err, str) and cpu_err and resources["cpu_temperature_status"] != "ok":
        resources["cpu_temperature_error"] = cpu_err


# ---------------------------------------------------------------------------
# answer verification (phase 0: exact / math / answer-contract)
# ---------------------------------------------------------------------------

ANSWER_RE = re.compile(r"ANSWER:\s*([^\n]*)", re.IGNORECASE)


def extract_answer(text: str) -> str:
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1].strip() if lines else ""


def _num(x: str) -> Optional[float]:
    x = x.strip().replace(",", "").replace("$", "").rstrip(".")
    m = re.search(r"^-?\d+(?:\.\d+)?$", x)
    if not m:
        m = re.search(r"^-?\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?$", x)
    if not m:
        return None
    try:
        if "/" in x:
            a, b = x.split("/")
            return float(a) / float(b)
        return float(x)
    except (ValueError, ZeroDivisionError):
        # fallback: trailing number, e.g. "7 × 8 = 56" or "the answer: 42."
        m = re.search(r"[-+]?\d+(?:\.\d+)?", x)
        if m:
            try:
                return float(m.group())
            except ValueError:
                return None
        return None


def check_exact(ctx: dict, spec: dict) -> dict:
    got = ctx["response"].strip()
    want = str(spec["value"]).strip()
    # trailing sentence punctuation is not a wrong answer ('pong.' == 'pong'),
    # consistent with how check_answer already treats it
    ok = _strip_end_punct(got).lower() == _strip_end_punct(want).lower()
    return {"passed": ok, "expected": want, "actual": got[:200],
            "content_ok": ok or _value_anywhere(got, want)}


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).lower()


def _strip_end_punct(s: str) -> str:
    """Trailing sentence punctuation only ('B.' -> 'B', '11:55.' -> '11:55').
    Applied to both sides of a comparison so it can't collide distinct values."""
    return s.rstrip(".,;:!?'\")").strip()


# --- content-vs-form split ------------------------------------------------ --
# A sampled (or just talkative) model gets the right value and dresses it up:
# 'ANSWER: **408**', 'ANSWER: 408 items', 'ANSWER: A is the knight'. Scored
# strictly that is a fail; scored leniently it stops measuring instruction
# adherence. So both numbers are recorded: `passed` stays the strict contract
# verdict (comparable with the recorded baselines), and `content_ok` answers a
# different question — *was the expected value actually delivered?* — which is
# what separates "the model is wrong" from "the model did not format it".

_DECOR_RE = re.compile(r"[*_~`$\"'\[\]{}()]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
                        "01234567890123456789")
_NUM_RE = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d+(?:\.\d+)?")


def _undecorate(s: str) -> str:
    """Markdown / quote / parenthesis decoration, not words."""
    return _DECOR_RE.sub("", str(s))


def _numbers_in(s: str) -> list[float]:
    out = []
    for m in _NUM_RE.finditer(str(s).translate(_DIGITS)):
        tok = m.group()
        if "," in tok and re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", tok):
            tok = tok.replace(",", "")      # thousands separator, not a list
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def _value_anywhere(got: str, want: str) -> bool:
    """Whole-reply version of 'delivered': does the reply contain `want` as a
    whole word, anywhere?  Used by `exact`, whose contract is the entire reply —
    a preamble there is a strict fail, but the value was still produced."""
    text = _undecorate(got).lower()
    return any(re.search(r"(?<![\w.])" + re.escape(w.lower()) + r"(?![\w.])", text)
               for w in [str(want).strip()] if w)


def _value_present(got: str, want: str, numeric: bool = False) -> bool:
    """Is `want` delivered at the front of `got`, ignoring decoration and prose
    lead-ins?  A formatting-tolerance signal only: it can say content_ok for a
    wrong-but-well-formed sentence ('A is the knave'), which is why the strict
    `passed` verdict — not this — is what scores the run.

    Deliberately narrow: the value has to appear as a whole word (or, for
    numbers, as a whole number token), so 'no' does not hide inside 'not only'
    and 12 does not hide inside 112."""
    parts = [p.strip() for p in str(want).split(",") if p.strip()]
    if not parts:
        return False
    text = _undecorate(got).strip()
    if numeric:
        w = _num(str(want))
        return w is not None and any(math.isclose(n, w, rel_tol=1e-6, abs_tol=1e-9)
                                    for n in _numbers_in(text))
    if len(parts) > 1:            # ordered lists: 'A1B2, C3D4, E5F6'
        low = text.lower()
        pos = 0
        for p in parts:
            m = re.search(r"(?<![\w.])" + re.escape(p.lower()) + r"(?![\w.])", low[pos:])
            if not m:
                return False
            pos += m.end()
        return True
    want_l = parts[0].lower()
    leadin = re.sub(r"^\s*(?:the\s+)?(?:final\s+|correct\s+)?(?:answer|result)\s*(?:is|:)?\s*"
                    r"|^\s*(?:it|that|so|therefore)\s+(?:is|must\s+be|would\s+be)\s+",
                    "", text, flags=re.I).strip()
    for cand in (text, leadin):
        if re.match(re.escape(want_l) + r"(?![\w.])", cand.lower()):
            return True
    return False


def check_answer(ctx: dict, spec: dict) -> dict:
    """ANSWER: contract with optional numeric equivalence."""
    got = extract_answer(ctx["response"])
    want = spec.get("value")
    if want is None:
        return {"passed": False, "expected": None, "actual": got[:200],
                "detail": "no expected value"}
    numeric = bool(spec.get("numeric"))
    if numeric:
        a, b = _num(got), _num(str(want))
        if a is None or b is None:
            ok = got.lower() == str(want).lower()
        else:
            ok = math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
    elif spec.get("compact"):
        ok = _norm(_strip_end_punct(got)) == _norm(_strip_end_punct(str(want)))
    else:
        ok = (_strip_end_punct(got).lower() == _strip_end_punct(str(want)).lower())
    return {"passed": ok, "expected": want, "actual": got[:200],
            "content_ok": ok or _value_present(got, str(want), numeric)}


def check_math(ctx: dict, spec: dict) -> dict:
    """ANSWER: contract, numeric equivalence only."""
    return check_answer(ctx, {**spec, "numeric": True})


# --- safe arithmetic eval (tool-argument expressions) -----------------------

_AE_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
              ast.FloorDiv: operator.floordiv}


def safe_eval(expr: str):
    node = ast.parse(expr, mode="eval").body

    def ev(n: ast.AST):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _AE_BINOPS:
            return _AE_BINOPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(f"unsupported in expression: {ast.dump(n)}")

    return ev(node)


# --- instruction-following constraints --------------------------------------

# a sentence ends at terminal punctuation followed by whitespace, a closing
# quote/bracket (…Licht." — the quote would otherwise hide the final period),
# or end-of-text
SENT_RE = re.compile(r"[.!?]+(?:\s|['\")\]]|$)")


def _word_re(w: str) -> re.Pattern:
    return re.compile(r"(?<![\w'])" + re.escape(w) + r"(?![\w'])", re.IGNORECASE)


def check_constraints(ctx: dict, spec: dict) -> dict:
    text = ctx["response"]
    checks: list[dict] = []
    for c in spec["checks"]:
        t = c["type"]
        if t == "sentences":
            n = len(SENT_RE.findall(text.strip()))
            if "count" in c:
                ok = n == c["count"]
                label = f"sentences=={c['count']}"
            elif "max" in c:
                ok = n <= c["max"]
                label = f"sentences<={c['max']}"
            elif "min" in c:
                ok = n >= c["min"]
                label = f"sentences>={c['min']}"
            else:
                ok, label = False, "sentences: bad spec"
            checks.append({"check": label, "passed": ok, "actual": n})
        elif t == "words":
            n = len(re.findall(r"\S+", text))
            if "count" in c:
                ok = n == c["count"]
            else:
                ok = c.get("min", 0) <= n <= c.get("max", 10 ** 9)
            checks.append({"check": f"words:{c}", "passed": ok, "actual": n})
        elif t == "include_all":
            missing = [w for w in c["words"] if not _word_re(w).search(text)]
            checks.append({"check": f"include {c['words']}", "passed": not missing,
                           "missing": missing})
        elif t == "exclude_any":
            present = [w for w in c["words"] if _word_re(w).search(text)]
            checks.append({"check": f"exclude {c['words']}", "passed": not present,
                           "present": present})
        elif t == "no_chars":
            found = [ch for ch in c["chars"] if ch in text]
            checks.append({"check": f"no_chars {c['chars']!r}", "passed": not found,
                           "found": found})
        elif t == "lines":
            lines = [ln for ln in text.strip().splitlines() if ln.strip()]
            ok = len(lines) == c["count"]
            if "prefix" in c:
                ok = ok and all(ln.lstrip().startswith(c["prefix"]) for ln in lines)
            checks.append({"check": f"lines:{c}", "passed": ok,
                           "actual": len(lines)})
        elif t == "first_line":
            lines = [ln for ln in text.strip().splitlines() if ln.strip()]
            got = lines[0].strip() if lines else ""
            ok = (got == c["line"]) if not c.get("ci") else (got.lower() == c["line"].lower())
            checks.append({"check": "first_line", "passed": ok, "actual": got[:120]})
        elif t == "json":
            obj, err = _extract_json(text)
            if not isinstance(obj, dict):
                checks.append({"check": "json_parse", "passed": False,
                               "detail": err or "expected a JSON object"})
            else:
                bad = []
                for key, want in c["shape"].items():
                    if key not in obj:
                        bad.append(f"missing {key}")
                        continue
                    val = obj[key]
                    wtype = want.get("type") if isinstance(want, dict) else want
                    wlen = want.get("len") if isinstance(want, dict) else None
                    expected_type = {"str": str, "int": int, "float": (int, float),
                                     "list": list, "dict": dict, "bool": bool}[wtype]
                    if not isinstance(val, expected_type) or (
                            wtype in ("int", "float") and isinstance(val, bool)):
                        bad.append(f"{key}: wrong type {type(val).__name__}")
                    elif isinstance(wlen, int) and not (isinstance(val, (list, str, dict))
                                                        and len(val) == wlen):
                        bad.append(f"{key}: len != {wlen}")
                    if isinstance(want, dict) and want.get("items") == "str" \
                            and isinstance(val, list) and not all(isinstance(v, str) for v in val):
                        bad.append(f"{key}: items must be strings")
                checks.append({"check": "json_shape", "passed": not bad,
                               "detail": bad or None,
                               "actual": json.dumps(obj)[:200]})
        elif t == "script":
            # response must actually be written in the given script:
            # fraction of alphabetic chars inside `char_class` >= min_pct
            pat = re.compile(c.get("char_class", r"\w"))
            alpha = [ch for ch in text if ch.isalpha()]
            pct = (sum(1 for ch in alpha if pat.fullmatch(ch))
                   / len(alpha)) if alpha else 0.0
            min_pct = c.get("min_pct", 0.5)
            checks.append({"check": f"script>= {min_pct:.0%}", "passed":
                            bool(alpha) and pct >= min_pct,
                            "actual_pct": round(pct, 3),
                            "alpha_chars": len(alpha)})
        elif t == "case":
            alpha = [ch for ch in text if ch.isalpha()]
            if c["mode"] == "upper":
                ok = bool(alpha) and all(ch.isupper() for ch in alpha)
            else:
                ok = not alpha or all(ch.islower() for ch in alpha)
            checks.append({"check": f"all_{c['mode']}", "passed": ok})
        else:
            checks.append({"check": t, "passed": False,
                           "detail": f"unknown constraint type {t!r}"})
    passed = all(c["passed"] for c in checks)
    return {"passed": passed, "checks": checks}


def _extract_json(text: str):
    def reject_constant(value: str):
        raise ValueError(f"invalid JSON constant: {value}")

    try:
        return json.loads(text.strip(), parse_constant=reject_constant), None
    except ValueError as e:
        return None, str(e)


# --- coding: extract solution, run unittest suite ---------------------------

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

TEST_BOILERPLATE = '''
if __name__ == "__main__":
    import json as _json, sys as _sys
    _runner = unittest.TextTestRunner(verbosity=0)
    _res = _runner.run(
        unittest.defaultTestLoader.loadTestsFromModule(_sys.modules[__name__]))
    _fails = [str(t).split("\\n")[0]
              for t, _tb in list(_res.failures) + list(_res.errors)]
    _summary = {"total": _res.testsRun,
                "passed": _res.testsRun - len(_fails) - len(_res.skipped),
                "failed": _fails}
    print(_json.dumps(_summary))
    if len(_sys.argv) == 2:
        with open(_sys.argv[1], "w") as _f:
            _json.dump(_summary, _f)
    _sys.exit(0 if _res.wasSuccessful() else 1)
'''


def _expected_test_count(tests: str) -> int:
    # Embedded suites use direct test methods, with no generated/inherited cases.
    return sum(1 for cls in ast.parse(tests).body if isinstance(cls, ast.ClassDef)
               for method in cls.body if isinstance(method, ast.FunctionDef)
               and method.name.startswith("test_"))


def _protected_files_ok(root: str, files: dict) -> bool:
    for name, expected in files.items():
        try:
            with open(os.path.join(root, name)) as f:
                if f.read() != expected:
                    return False
        except OSError:
            return False
    return True


def _run_test_command(cmd: list[str], cwd: str, timeout: float,
                      expected_tests: Optional[int] = None,
                      protected_files: Optional[dict] = None) -> dict:
    protected = protected_files or {}
    if not _protected_files_ok(cwd, protected):
        return {"passed": False, "detail": "protected test files changed or missing"}
    with tempfile.TemporaryDirectory(prefix="llmbench-verdict-") as verdict_dir:
        result_path = os.path.join(verdict_dir, "result.json")
        # Embedded suites report out-of-band: arbitrary solution stdout is not
        # test-runner evidence. This is integrity checking, not a Python sandbox.
        argv = cmd + [result_path] if expected_tests is not None else cmd
        try:
            proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"passed": False, "detail": "test run timed out"}
        summary = None
        if expected_tests is not None:
            try:
                with open(result_path) as f:
                    summary = json.load(f)
            except (OSError, ValueError):
                pass
        else:
            for line in reversed(proc.stdout.splitlines()):
                if line.strip().startswith('{"total"'):
                    try:
                        summary = json.loads(line)
                    except ValueError:
                        pass
                    break
    unchanged = _protected_files_ok(cwd, protected)
    valid = (isinstance(summary, dict)
             and type(summary.get("total")) is int and summary["total"] > 0
             and type(summary.get("passed")) is int
             and summary["passed"] == summary["total"]
             and summary.get("failed") == []
             and (expected_tests is None or summary["total"] == expected_tests))
    return {"passed": proc.returncode == 0 and unchanged and valid,
            "tests": summary, "exit_code": proc.returncode,
            "detail": ("protected test files changed or missing" if not unchanged
                       else "missing, incomplete, or failed test run"
                       if not valid or proc.returncode else None),
            "stdout_tail": proc.stdout[-600:], "stderr_tail": proc.stderr[-600:]}


def _extract_code(response: str) -> str:
    m = CODE_BLOCK_RE.search(response)
    return m.group(1) if m else response


def check_code(ctx: dict, spec: dict) -> dict:
    # CLI backends usually wrote the solution to a file in the scratch dir;
    # api backends require extraction from the response text.
    scratch = ctx.get("scratch")
    code, source = None, "response"
    if scratch:
        sol = os.path.join(scratch, "solution.py")
        if os.path.isfile(sol):
            try:
                with open(sol) as f:
                    code = f.read()
                source = "scratch/solution.py"
            except OSError:
                code = None
    if code is None:
        code = _extract_code(ctx["response"])
    work = os.path.join(ctx["out_dir"], "code", ctx["task_id"].replace("/", "__"))
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "solution.py"), "w") as f:
        f.write(code)
    tests = spec["tests"] + TEST_BOILERPLATE
    with open(os.path.join(work, "test.py"), "w") as f:
        f.write(tests)
    verdict = _run_test_command(
        [sys.executable, "test.py"], work, spec.get("timeout", 60),
        _expected_test_count(spec["tests"]), {"test.py": tests})
    return {**verdict, "source": source, "code_dir": work}


def check_file(ctx: dict, spec: dict) -> dict:
    """Verify a file the agent created in the scratch dir."""
    p = os.path.join(ctx["scratch"], spec["path"])
    if not os.path.isfile(p):
        return {"passed": False, "expected": spec.get("content"),
                "actual": None, "detail": "file missing"}
    with open(p) as f:
        content = f.read()
    ok = True
    if spec.get("content") is not None:
        ok = ok and content == spec["content"]
    if "regexp" in spec:
        ok = ok and bool(re.search(spec["regexp"], content, re.S))
    return {"passed": ok, "expected": spec.get("content"),
            "actual": content[:200]}


def check_run(ctx: dict, spec: dict) -> dict:
    """Run a command in the scratch dir (post-task) and require all tests pass."""
    cmd = spec["cmd"]
    if isinstance(cmd, str):
        import shlex
        cmd = shlex.split(cmd)
    return _run_test_command(cmd, ctx["scratch"], spec.get("timeout", 120),
                             spec.get("expected_tests"), spec.get("protected_files"))


# --- tool calling -------------------------------------------------------------

def _args_ok(args: dict, subset: dict) -> bool:
    for k, v in subset.items():
        if k not in args:
            return False
        a = args[k]
        if isinstance(v, str):
            if str(a).lower() != str(v).lower():
                return False
        elif a != v:
            return False
    return True


def check_toolcall(ctx: dict, spec: dict) -> dict:
    calls = ctx.get("tool_calls") or []
    checks: list[dict] = []
    definitions = {d["function"]["name"]: d["function"]["parameters"]
                   for d in ctx.get("tools") or []}
    for call in calls:
        args = call["args"]
        schema = definitions.get(call["name"])
        # The suite advertises flat string/integer arguments. Validate the
        # required fields as well as any supplied known optional properties.
        valid = isinstance(args, dict)
        if definitions:
            valid = valid and schema is not None
            if valid:
                valid = all(key in args for key in schema.get("required", []))
                valid = valid and all(
                    type(args[key]) is {"string": str, "integer": int}[prop["type"]]
                    for key, prop in schema["properties"].items() if key in args)
        if not valid:
            return {"passed": False, "content_ok": False, "calls": calls,
                    "checks": [{"check": "tool argument schema", "passed": False,
                                "actual": call}]}
    if spec.get("no_calls"):
        checks.append({"check": "no_calls", "passed": not calls,
                       "actual_calls": len(calls)})
    for want in spec.get("calls", []):
        name, subset = want["name"], want.get("args_subset") or {}
        match = None
        for c in calls:
            if c["name"] == name and _args_ok(c["args"], subset):
                match = c
                break
        entry = {"check": f"call:{name}", "passed": match is not None,
                 "expected": {"name": name, "args_subset": subset},
                 "actual": match["args"] if match else
                         [c["args"] for c in calls]}
        if want.get("args_eval"):
            # e.g. {"key": "expression", "expect": 5888} — safe-eval an arg
            key, expect = want["args_eval"]["key"], want["args_eval"]["expect"]
            ev_ok = False
            for c in calls:
                if c["name"] != name or key not in c["args"]:
                    continue
                try:
                    ev_ok = math.isclose(safe_eval(str(c["args"][key])),
                                         float(expect), rel_tol=1e-9)
                except Exception:  # noqa: BLE001
                    ev_ok = False
            entry["check"] += f"[eval {key}=={expect}]"
            entry["passed"] = match is not None and ev_ok
        checks.append(entry)
    if "max_calls" in spec:
        checks.append({"check": "max_calls", "passed": len(calls) <= spec["max_calls"],
                       "actual": len(calls)})
    if "min_calls" in spec:
        checks.append({"check": "min_calls", "passed": len(calls) >= spec["min_calls"],
                       "actual": len(calls)})
    if "answer" in spec:
        sub = check_answer(ctx, {"value": spec["answer"],
                                 "numeric": spec.get("numeric"),
                                 "compact": spec.get("compact")})
        checks.append({"check": "answer", "passed": sub["passed"],
                       "content_ok": sub["content_ok"],
                       "expected": sub["expected"], "actual": sub["actual"]})
    out = {"passed": all(c["passed"] for c in checks), "checks": checks,
           "calls": [{"name": c["name"], "args": c["args"]} for c in calls]}
    if "answer" in spec:
        # a tool task can deliver the value while failing the call contract
        out["content_ok"] = all(c.get("content_ok", c["passed"]) for c in checks)
    return out


def _walk(moves: str, grid: list[str], start):
    """Follow a move string: returns (final_pos, None) or (None, why it broke)."""
    deltas = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    r, c = start
    for i, mv in enumerate(moves):
        if mv not in deltas:
            return None, f"move {i + 1} ({mv}) is not U/D/L/R"
        r += deltas[mv][0]
        c += deltas[mv][1]
        if not (0 <= r < len(grid) and 0 <= c < len(grid[0])):
            return None, f"move {i + 1} ({mv}) leaves the grid"
        if grid[r][c] == "#":
            return None, f"move {i + 1} ({mv}) hits a wall"
    return (r, c), None


def check_gridpath(ctx: dict, spec: dict) -> dict:
    """Verify a move-string (U/D/L/R) is a shortest valid path on the grid."""
    got = extract_answer(ctx["response"]).upper().replace(" ", "")
    grid, expect_len = spec["grid"], spec["expect_len"]
    start = goal = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "S":
                start = (r, c)
            if ch == "G":
                goal = (r, c)
    # content_ok asks the other question: is a correct path present anywhere in
    # the answer, even dressed up ("**DRRRU**", "DRRRU (8 moves)")?
    content_ok = any(_walk(run, grid, start)[0] == goal and len(run) == expect_len
                     for run in set(re.findall(r"[UDLR]+", _undecorate(got))))
    if not re.fullmatch(r"[UDLR]+", got):
        return {"passed": False, "expected": f"{expect_len} moves",
                "actual": got[:60], "detail": "not a pure U/D/L/R move string",
                "content_ok": content_ok}
    pos, bad = _walk(got, grid, start)
    if bad:
        return {"passed": False, "expected": f"{expect_len} moves",
                "actual": got[:60], "detail": bad, "content_ok": content_ok}
    return {"passed": pos == goal and len(got) == expect_len,
            "expected": f"{expect_len} moves ending at G",
            "actual": f"{got} ({len(got)} moves)", "content_ok": content_ok}


VERIFIERS: dict[str, Callable[[dict, dict], dict]] = {
    "exact": check_exact,
    "answer": check_answer,
    "math": check_math,
    "constraints": check_constraints,
    "code": check_code,
    "file": check_file,
    "gridpath": check_gridpath,
    "run": check_run,
    "toolcall": check_toolcall,
}


# ---------------------------------------------------------------------------
# backend: direct OpenAI-compatible API (ground-truth metrics)
# ---------------------------------------------------------------------------

def retryable_status(status: int) -> bool:
    """Is an HTTP error status worth another attempt?

    A 4xx other than the transient ones is a deterministic rejection of THIS
    request body (unsupported parameter, bad model id, context too long), so
    retrying only re-uploads it and wastes an equal amount of server work.
    Statuses alone — no engine-specific message parsing."""
    return status in (408, 425, 429) or status >= 500


@dataclass
class ChatResult:
    text: str = ""
    reasoning: str = ""
    ttft_first_content_s: Optional[float] = None   # request sent -> first content token
    ttft_first_reasoning_s: Optional[float] = None  # request sent -> first reasoning token
    total_s: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    content_chunks: int = 0      # stream deltas, not necessarily tokens
    reasoning_chunks: int = 0
    content_intervals: int = 0
    content_interval_seconds: float = 0.0
    _content_last_at: Optional[float] = None
    tool_calls: list = field(default_factory=list)  # [{id, name, args}]
    error: Optional[str] = None
    retryable: bool = True       # False = deterministic client-side rejection
    raw_last: Optional[dict] = None


class ApiBackend:
    name = "api"

    def __init__(self, endpoint: str, model: str, api_key: str = "llmbench",
                 max_tokens: Optional[int] = None, temperature: Optional[float] = None,
                 timeout: float = 600.0):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout

    def request_body(self, messages: list[dict],
                     tools: Optional[list] = None) -> dict:
        """The OpenAI-compatible chat body. Engine-agnostic on purpose: only
        fields in the chat-completions schema are ever sent."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        # temperature is OMITTED when unset (never sent as null): an absent
        # parameter means "use what the endpoint has configured for this
        # model", which is engine-agnostic. Endpoints that reject sampling
        # overrides outright (OpenAI-style reasoning models answer
        # "Unsupported parameter: 'temperature'") are only benchmarkable
        # when the key is absent. Pass --temperature 0 to keep greedy
        # decoding, which is what the recorded baselines used.
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if tools:
            body["tools"] = tools
        return body

    def chat(self, messages: list[dict], tools: Optional[list] = None) -> ChatResult:
        body = self.request_body(messages, tools)

        scheme, _, rest = self.endpoint.partition("://")
        if scheme not in ("http", "https") or not rest:
            raise ValueError(f"endpoint must be an http(s) URL: {self.endpoint!r}")
        hostport, _, path = rest.partition("/")
        conn_cls = (http.client.HTTPSConnection if scheme == "https"
                    else http.client.HTTPConnection)
        conn = conn_cls(hostport, timeout=self.timeout)
        req_path = "/" + path + "/chat/completions"  # path e.g. "v1"
        req_body = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        res = ChatResult()
        t0 = time.monotonic()
        deadline = t0 + self.timeout
        done = False  # stream completed with [DONE]
        try:
            conn.request("POST", req_path, body=req_body, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err = resp.read(4000).decode(errors="replace")
                res.error = f"HTTP {resp.status}: {err[:500]}"
                res.retryable = retryable_status(resp.status)
                res.total_s = time.monotonic() - t0
                return res

            buf = b""
            tc_acc: dict[int, dict] = {}
            while True:
                # real per-task wall limit: the socket timeout alone only
                # bounds one idle read, so a stream trickling bytes could run
                # unbounded. Re-arm the timeout for the time that is left, and
                # read with read1() (at most one syscall) so the deadline is
                # re-checked as soon as any bytes arrive, not after a buffer
                # has been filled.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"{self.timeout:.0f}s limit reached")
                if conn.sock is not None:
                    conn.sock.settimeout(min(self.timeout, remaining))
                chunk = resp.read1(65536)
                if not chunk:
                    if not done and res.finish_reason is None:
                        res.error = "stream interrupted (EOF before completion)"
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        done = True
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    choices = ev.get("choices") or []
                    if choices:
                        self._apply_delta(res, choices[0], t0, tc_acc)
                    usage = ev.get("usage")
                    if usage:
                        res.prompt_tokens = usage.get("prompt_tokens")
                        res.completion_tokens = usage.get("completion_tokens")
                        res.total_tokens = usage.get("total_tokens")
                        res.raw_last = usage
                if done:
                    break
            for idx in sorted(tc_acc):
                d = tc_acc[idx]
                try:
                    args = json.loads(d["args"]) if d["args"].strip() else {}
                except json.JSONDecodeError:
                    args = {"_raw": d["args"]}
                res.tool_calls.append({"id": d["id"], "name": d["name"], "args": args})
        except Exception as e:  # noqa: BLE001
            if done:
                pass  # stream completed; a late local failure is harmless
            elif isinstance(e, TimeoutError):
                res.error = f"timeout after {self.timeout:.0f}s"
            elif not res.text and not res.tool_calls:
                res.error = f"{type(e).__name__}: {e}"
            else:
                # partial text arrived but the stream never finished — a
                # transport interruption, not a model verdict (so it retries)
                res.error = f"stream interrupted ({type(e).__name__}: {e})"
        finally:
            conn.close()
            res.total_s = time.monotonic() - t0
        return res

    def _apply_delta(self, res: "ChatResult", choice: dict, t0: float,
                      tc_acc: dict[int, dict]) -> None:
        """One streaming delta -> outcome fields. `reasoning_content` is the
        DeepSeek-lineage alias of `reasoning` (vLLM's qwen emits the latter,
        llama.cpp/Ollama thinking models the former) — capture both so the
        Reasoning artifact does not silently vanish per engine."""
        delta = choice.get("delta") or {}
        rc = delta.get("reasoning") or delta.get("reasoning_content")
        if rc:
            res._content_last_at = None
            if res.ttft_first_reasoning_s is None:
                res.ttft_first_reasoning_s = time.monotonic() - t0
            res.reasoning += rc
            res.reasoning_chunks += 1
        c = delta.get("content")
        if c:
            now = time.monotonic()
            if res.ttft_first_content_s is None:
                res.ttft_first_content_s = now - t0
            if res._content_last_at is not None and now > res._content_last_at:
                res.content_intervals += 1
                res.content_interval_seconds += now - res._content_last_at
            res._content_last_at = now
            res.text += c
            res.content_chunks += 1
        if delta.get("tool_calls"):
            res._content_last_at = None
        for tcall in delta.get("tool_calls") or []:
            idx = tcall.get("index", 0)
            d = tc_acc.setdefault(idx, {"id": None, "name": "", "args": ""})
            if tcall.get("id"):
                d["id"] = tcall["id"]
            fn = tcall.get("function") or {}
            if fn.get("name"):
                d["name"] += fn["name"]
            if fn.get("arguments") is not None:
                d["args"] += fn["arguments"]
        if choice.get("finish_reason"):
            res.finish_reason = choice["finish_reason"]

    @staticmethod
    def _est_if_missing(r: "ChatResult", prompt: str) -> str:
        """Token source. When the engine reports no usage (no streamed usage
        chunk) fall back to the same ~4 chars/token estimate as the CLI
        backends, instead of leaving the token columns null (which totals
        silently count as 0)."""
        if r.prompt_tokens is None and r.completion_tokens is None:
            r.prompt_tokens = _est_tokens(prompt)
            r.completion_tokens = _est_tokens(r.text)
            r.total_tokens = (r.prompt_tokens or 0) + \
                               (r.completion_tokens or 0)
            return "estimate"
        if r.total_tokens is None:
            r.total_tokens = (r.prompt_tokens or 0) + \
                              (r.completion_tokens or 0)
        return "server"

    def warmup(self) -> None:
        self.chat([{"role": "user", "content": "Reply with the single word: ready"}])

    def run(self, t: dict, scratch: str,
            set_root: Callable[[int], None]) -> "TaskOutcome":
        msgs = []
        if t.get("system"):
            msgs.append({"role": "system", "content": t["system"]})
        msgs.append({"role": "user", "content": t["prompt"]})
        prompt_text = (t["system"] + "\n\n" + t["prompt"]) \
            if t.get("system") else t["prompt"]
        r = self.chat(msgs, tools=t.get("tools"))
        token_source = self._est_if_missing(r, prompt_text)
        o = TaskOutcome(
            text=r.text, reasoning=r.reasoning, ttft_s=r.ttft_first_content_s,
            ttft_model_s=min((v for v in (r.ttft_first_content_s,
                                          r.ttft_first_reasoning_s) if v is not None),
                             default=None),
            ttft_first_reasoning_s=r.ttft_first_reasoning_s,
            ttft_first_text_event_s=r.ttft_first_content_s,
            content_delta_rate=(round(r.content_intervals / r.content_interval_seconds, 2)
                                if r.content_interval_seconds >= 0.25 else None),
            total_s=r.total_s,
            prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
            total_tokens=r.total_tokens, token_source=token_source,
            finish_reason=r.finish_reason, error=r.error, tool_calls=r.tool_calls,
            content_chunks=r.content_chunks, reasoning_chunks=r.reasoning_chunks,
            retryable=r.retryable)
        o._api_content_intervals = r.content_intervals
        o._api_content_interval_seconds = r.content_interval_seconds
        return o


# ---------------------------------------------------------------------------
# unified task outcome + CLI backends (dsh / codex / claude)
# ---------------------------------------------------------------------------

def _est_tokens(s: str) -> int:
    """Rough token estimate when the CLI reports no usage (~4 chars/token)."""
    return max(1, len(s) // 4)


@dataclass
class TaskOutcome:
    text: str = ""
    reasoning: str = ""
    ttft_s: Optional[float] = None            # request sent -> first output
    ttft_model_s: Optional[float] = None      # -> first MODEL-originated output
    ttft_first_reasoning_s: Optional[float] = None
    ttft_first_text_event_s: Optional[float] = None
    content_delta_rate: Optional[float] = None
    total_s: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    token_source: str = "server"              # or "estimate"
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    exit_code: Optional[int] = None
    stderr_tail: str = ""
    tool_calls: list = field(default_factory=list)
    events: list = field(default_factory=list)  # compact event summaries (CLI)
    content_chunks: Optional[int] = None
    reasoning_chunks: Optional[int] = None
    retryable: bool = True      # False: retrying this task cannot help


class CliBackend:
    """Base for CLI backends: spawn the CLI in a scratch dir and stream stdout.

    TTFT for CLI backends = time to first stdout byte (includes CLI startup;
    the api backend's TTFT is the server-side request->first-token metric).
    """

    name = "cli"

    def __init__(self, cfg: "RunConfig"):
        self.cfg = cfg
        self._prompt: str = ""

    # -- subclass hooks -------------------------------------------------------
    def build(self, t: dict, scratch: str) -> tuple[list[str], dict]:
        raise NotImplementedError

    def stdin_for(self, t: dict) -> "str | None":
        """Text to feed the child's stdin (None = /dev/null). Override when
        the prompt cannot fit an argv argument (per-argument length limit)."""
        return None

    def parse_line(self, outcome: TaskOutcome, line: str) -> None:  # noqa: B027
        pass

    def finalize(self, outcome: TaskOutcome) -> None:  # noqa: B027
        if outcome.exit_code not in (0, None) and not outcome.error:
            outcome.error = (f"{self.name} exit {outcome.exit_code}: "
                             f"{outcome.stderr_tail[-300:]}")
        if outcome.completion_tokens is None:
            outcome.completion_tokens = _est_tokens(outcome.text)
            est_prompt = getattr(outcome, "_est_prompt", self._prompt)
            outcome.prompt_tokens = _est_tokens(est_prompt)
            outcome.total_tokens = (outcome.prompt_tokens or 0) + \
                                   (outcome.completion_tokens or 0)
            outcome.token_source = "estimate"
        elif outcome.total_tokens is None:
            outcome.total_tokens = (outcome.prompt_tokens or 0) + \
                                   (outcome.completion_tokens or 0)

    def warmup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llmbench-warm-") as wd:
            self.run({"prompt": "Reply with the single word: ready"}, wd,
                     lambda pid: None)

    # -- generic process runner ----------------------------------------------
    def run(self, t: dict, scratch: str,
            set_root: Callable[[int], None]) -> TaskOutcome:
        cfg = self.cfg
        cmd, env = self.build(t, scratch)
        outcome = TaskOutcome()
        outcome._pi_tools_mode = self.name == "pi" and bool(t.get("tools"))
        outcome._est_prompt = self.full_prompt(t)  # per-outcome; self._prompt races under --concurrency > 1
        stdin_text = self.stdin_for(t)
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd, cwd=scratch, env=env,
            stdin=subprocess.PIPE if stdin_text is not None
            else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        th = eth = ith = None
        try:
            set_root(proc.pid)
            deadline = t0 + cfg.timeout

            q: "queue.Queue" = queue.Queue()
            err_chunks: list[bytes] = []

            def reader() -> None:
                assert proc.stdout is not None
                try:
                    while True:
                        chunk = proc.stdout.read1(4096)
                        if not chunk:
                            break
                        q.put(chunk)
                finally:
                    # sentinel even on a read error — without it the drain loop
                    # would spin until the deadline on a dead pipe
                    q.put(None)

            def err_drain() -> None:
                # drain stderr concurrently: a verbose CLI writing >64 KiB to
                # stderr would otherwise deadlock on the full pipe buffer
                assert proc.stderr is not None
                try:
                    while True:
                        chunk = proc.stderr.read1(65536)
                        if not chunk:
                            break
                        if len(b"".join(err_chunks)) < 8192:
                            err_chunks.append(chunk)
                except (OSError, ValueError):
                    pass

            th = threading.Thread(target=reader, daemon=True)
            th.start()
            eth = threading.Thread(target=err_drain, daemon=True)
            eth.start()
            stdin_errors: list[str] = []

            def feed_stdin() -> None:
                try:
                    assert proc.stdin is not None
                    proc.stdin.write(stdin_text.encode())
                    proc.stdin.close()
                except (OSError, ValueError) as e:
                    stdin_errors.append(f"stdin feed failed: {e}")

            if stdin_text is not None:
                # A large write can block if the child stops consuming stdin.
                # Keep the main thread free to enforce the same wall deadline.
                ith = threading.Thread(target=feed_stdin, daemon=True)
                ith.start()
            buf = b""
            closed = False
            while not closed:
                drained = False
                while not drained:
                    try:
                        chunk = q.get(timeout=0.1)
                    except queue.Empty:
                        break
                    drained = True
                    if chunk is None:
                        closed = True
                        break
                    if outcome.ttft_s is None and chunk.strip():
                        outcome.ttft_s = time.monotonic() - t0
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        self.parse_line(outcome, line.decode(errors="replace").rstrip("\r"))
                if time.monotonic() >= deadline:
                    self._kill(proc)
                    if not outcome.error:
                        outcome.error = f"timeout after {cfg.timeout:.0f}s"
                    break
            if buf.strip():
                # a final event without a trailing newline must not be dropped
                self.parse_line(outcome, buf.decode(errors="replace").rstrip("\r"))
            try:
                outcome.exit_code = proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                self._kill(proc)
                outcome.exit_code = proc.wait()
                if not outcome.error:
                    outcome.error = f"timeout after {cfg.timeout:.0f}s"
            for thread in (th, eth, ith):
                if thread is not None:
                    thread.join(timeout=5)
            if stdin_errors and not outcome.error:
                outcome.error = stdin_errors[0]
            outcome.stderr_tail = b"".join(err_chunks)[-1200:].decode(errors="replace")
            outcome.total_s = time.monotonic() - t0
            if outcome.ttft_model_s is not None:  # parse_line stored a monotonic clock value
                outcome.ttft_model_s = round(outcome.ttft_model_s - t0, 3)
            if self.name == "pi":
                for attr, target in (("_pi_first_reasoning_at", "ttft_first_reasoning_s"),
                                     ("_pi_first_text_at", "ttft_first_text_event_s")):
                    stamp = getattr(outcome, attr, None)
                    if stamp is not None:
                        setattr(outcome, target, round(stamp - t0, 3))
                seconds = getattr(outcome, "_pi_text_seconds", 0.0)
                if seconds >= 0.25:
                    outcome.content_delta_rate = round(outcome._pi_text_intervals / seconds, 2)
            if outcome._pi_tools_mode:
                outcome._pi_tools_ready = os.path.isfile(os.path.join(scratch, "llmbench-tools-ready"))
            self.finalize(outcome)
            self.after_run(scratch)
            return outcome
        finally:
            # CLI children have their own session, so Ctrl-C in the parent
            # does not stop them. Always reap them and close their streams.
            if proc.poll() is None:
                self._kill(proc)
            proc.wait()
            for thread in (th, eth, ith):
                if thread is not None and thread.ident is not None:
                    thread.join(timeout=5)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()

    def after_run(self, scratch: str) -> None:  # noqa: B027
        pass

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), 9)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass

    @staticmethod
    def full_prompt(t: dict) -> str:
        p = t["prompt"]
        return (t["system"] + "\n\n" + p) if t.get("system") else p


class DshBackend(CliBackend):
    """dsh --profile headless — one task, prints the final assistant message.

    The per-run `--patch` overlay defines a self-contained provider
    (baseURL/api/key-env/models) plus the default-model routing, so
    `--endpoint` is honored exactly like on the codex backend and the
    user's ~/.dsh/settings.yaml is never touched.
    """

    name = "dsh"

    def build(self, t: dict, scratch: str) -> tuple[list[str], dict]:
        cfg = self.cfg
        self._prompt = self.full_prompt(t)
        patch = os.path.join(scratch, "llmbench.patch.yaml")
        with open(patch, "w") as f:
            f.write(
                "- id: llm-pi-ai\n"
                "  name: '@deepseek-ai/dsh-llm-pi-ai'\n"
                "  config:\n"
                "    providers:\n"
                "      llmbench:\n"
                f"        baseURL: {cfg.endpoint}\n"
                "        api: openai-completions\n"
                f"        apiKeyEnv: {cfg.dsh_api_key_env}\n"
                "        models:\n"
                f"          - id: {cfg.model}\n"
                "- id: agent-default-model\n"
                "  name: '@deepseek-ai/dsh-agent-default-model'\n"
                "  config:\n"
                "    provider: llmbench\n"
                f"    model: {cfg.model}\n")
        cmd = ["dsh", "--profile", "headless", "--patch", patch, self._prompt]
        env = dict(os.environ)
        env[cfg.dsh_api_key_env] = cfg.api_key
        return cmd, env

    def parse_line(self, outcome: TaskOutcome, line: str) -> None:
        outcome.text += line + "\n"
        outcome.finish_reason = "stop"

    def finalize(self, outcome: TaskOutcome) -> None:
        outcome.text = outcome.text.strip()
        # dsh is fully buffered: its only output is the final model message,
        # so first output byte IS first model output
        if outcome.ttft_model_s is None:
            outcome.ttft_model_s = outcome.ttft_s
        super().finalize(outcome)


class CodexBackend(CliBackend):
    """codex exec --json — JSONL events incl. per-turn token usage."""

    name = "codex"

    def build(self, t: dict, scratch: str) -> tuple[list[str], dict]:
        cfg = self.cfg
        prov = cfg.codex_provider
        self._prompt = self.full_prompt(t)
        cmd = [
            "codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral",
            "-C", scratch, "-m", cfg.model,
            "-c", f'model_provider="{prov}"',
            "-c", f'model_providers.{prov}.base_url="{cfg.endpoint}"',
            "-c", f'model_providers.{prov}.name="{prov}"',
            "--dangerously-bypass-approvals-and-sandbox", self._prompt,
        ]
        env = dict(os.environ)
        env["OPENAI_API_KEY"] = cfg.api_key
        return cmd, env

    def parse_line(self, outcome: TaskOutcome, line: str) -> None:
        line = line.strip()
        if not line.startswith("{"):
            return
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            return
        if ev.get("type") in ("item.started", "item.completed") \
                and outcome.ttft_model_s is None:
            outcome.ttft_model_s = time.monotonic()  # first model-originated action
        if ev.get("type") == "item.completed":
            item = ev.get("item") or {}
            it = item.get("type")
            if it == "agent_message":
                outcome.text = item.get("text", "")
                outcome.finish_reason = "stop"
            elif it == "error":
                outcome.events.append({"event": "error_item",
                                      "message": item.get("message")})
            elif it == "command_execution":
                outcome.events.append({
                    "event": "command",
                    "command": (item.get("command") or "")[:300],
                    "exit_code": item.get("exit_code")})
            else:
                outcome.events.append({"event": it})
        elif ev.get("type") == "turn.completed":
            usage = ev.get("usage") or {}
            outcome.prompt_tokens = usage.get("input_tokens")
            outcome.completion_tokens = usage.get("output_tokens")
            outcome.token_source = "server"
            outcome.events.append({"event": "turn.completed",
                                   "usage": usage})

    def finalize(self, outcome: TaskOutcome) -> None:
        outcome.text = outcome.text.strip()
        super().finalize(outcome)
        if not outcome.text and not outcome.error:
            outcome.error = "no agent_message received"


@contextmanager
def _claude_trust_lock():
    """Serialize read-modify-write cycles on ~/.claude.json. Two claude tasks
    running concurrently (e.g. --concurrency > 1) must not interleave their
    trust-entry edits and lose one another's (or the user's) state."""
    lf = open(os.path.expanduser("~/.claude.json.lock"), "a")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(lf, fcntl.LOCK_UN)
        lf.close()


def _claude_trust_write(data: dict, trust: str) -> None:
    """Atomic replace with a unique temp name (a fixed name would let a
    crashed writer's leftover be misattributed by a later replace)."""
    tmp = f"{trust}.llmbench.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, trust)


def _claude_project_key(scratch: str) -> str:
    """Project key the running claude CLI uses for the workspace trust entry.
    Recent claude versions key projects by the enclosing git root, not the
    cwd — so a trust entry under the scratch path is silently ignored
    ("workspace has not been trusted") and the allowlist never applies."""
    try:
        root = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                              cwd=scratch, capture_output=True, text=True,
                              timeout=5).stdout.strip()
        if root and os.path.isdir(root):
            return root
    except (OSError, subprocess.SubprocessError):
        pass
    return scratch


_CLAUDE_TRUST_ADDED: dict[str, bool] = {}


def _claude_prepare(scratch: str) -> None:
    """Make a scratch dir usable for non-interactive agentic claude runs:
    1. project-level allowlist (<scratch>/.claude/settings.json)
    2. pre-accept the workspace-trust dialog in ~/.claude.json (documented
       workaround — claude refuses the allowlist in untrusted workspaces, and
       --dangerously-skip-permissions cannot be used as root)
    """
    os.makedirs(os.path.join(scratch, ".claude"), exist_ok=True)
    with open(os.path.join(scratch, ".claude", "settings.json"), "w") as f:
        json.dump({"permissions": {"allow": ["Bash", "Read", "Write", "Edit"]}},
                  f, indent=1)
    trust = os.path.expanduser("~/.claude.json")
    with _claude_trust_lock():
        data = {}
        if os.path.isfile(trust):
            try:
                with open(trust) as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError):
                data = {}
        key = _claude_project_key(scratch)
        pre = (data.get("projects") or {}).get(key, {}).get("hasTrustDialogAccepted")
        entry = data.setdefault("projects", {}).setdefault(key, {})
        entry["hasTrustDialogAccepted"] = True
        _CLAUDE_TRUST_ADDED[key] = not pre
        _claude_trust_write(data, trust)


class ClaudeBackend(CliBackend):
    """claude -p --output-format stream-json (Anthropic-protocol endpoint;
    vLLM >= 0.23 serves /v1/messages natively, no bridge needed)."""

    name = "claude"

    def build(self, t: dict, scratch: str) -> tuple[list[str], dict]:
        cfg = self.cfg
        self._prompt = t["prompt"]
        _claude_prepare(scratch)
        root = cfg.endpoint[:-3] if cfg.endpoint.endswith("/v1") else cfg.endpoint
        cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose",
              "--model", cfg.model,
              "--no-session-persistence", t["prompt"]]
        if t.get("system"):
            cmd += ["--append-system-prompt", t["system"]]
        env = dict(os.environ)
        env["ANTHROPIC_BASE_URL"] = root
        env["ANTHROPIC_AUTH_TOKEN"] = cfg.api_key
        env["ANTHROPIC_API_KEY"] = cfg.api_key
        return cmd, env

    def parse_line(self, outcome: TaskOutcome, line: str) -> None:
        line = line.strip()
        if not line.startswith("{"):
            if line:
                outcome.text += line + "\n"
            return
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            return
        if ev.get("type") == "assistant":
            if outcome.ttft_model_s is None:
                outcome.ttft_model_s = time.monotonic()  # first assistant turn
            for blk in (ev.get("message") or {}).get("content") or []:
                if blk.get("type") == "text" and blk.get("text"):
                    outcome.text += blk["text"]
                    outcome.finish_reason = "stop"
        elif ev.get("type") == "result":
            if ev.get("result"):
                outcome.text = ev["result"]
            u = ev.get("usage") or {}
            outcome.prompt_tokens = u.get("input_tokens")
            outcome.completion_tokens = u.get("output_tokens")
            if outcome.prompt_tokens is not None and \
                    outcome.completion_tokens is not None:
                outcome.total_tokens = (outcome.prompt_tokens
                                        + outcome.completion_tokens)
            outcome.token_source = "server"
            if ev.get("subtype"):
                outcome.finish_reason = ev["subtype"]
            outcome.events.append({"event": "result", "usage": u})

    def finalize(self, outcome: TaskOutcome) -> None:
        super().finalize(outcome)
        if not outcome.text and not outcome.error:
            tail = outcome.stderr_tail[-300:].strip()
            outcome.error = (f"claude exit {outcome.exit_code}: {tail}"
                              if tail else
                              f"no result event (exit {outcome.exit_code})")

    def after_run(self, scratch: str) -> None:
        """Drop this run's trust entry from ~/.claude.json (it was only needed
        while the task ran; leaving them accumulates dead paths). Entries the
        user already had (pre-existing at prepare time) are left in place."""
        trust = os.path.expanduser("~/.claude.json")
        if not os.path.isfile(trust):
            return
        key = _claude_project_key(scratch)
        if not _CLAUDE_TRUST_ADDED.pop(key, False):
            return
        with _claude_trust_lock():
            try:
                with open(trust) as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError):
                return
            if (data.get("projects") or {}).pop(key, None) is None:
                return
            try:
                _claude_trust_write(data, trust)
            except OSError:
                pass


def _pi_usage_present(usage: Any) -> bool:
    """Pi normalizes missing provider usage to an all-zero usage object."""
    keys = ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
    return (isinstance(usage, dict)
            and all(k not in usage or (type(usage[k]) is int and usage[k] >= 0) for k in keys)
            and any(usage.get(k, 0) > 0 for k in keys))


class PiBackend(CliBackend):
    """pi --mode json — one-shot JSONL session events (assistant messages,
    usage, tool results). The per-run agent dir under scratch
    (PI_CODING_AGENT_DIR) carries a self-contained models.json defining the
    "llmbench" provider, so --endpoint/--model/--api-key are honored exactly
    like the dsh overlay and the user's ~/.pi/agent is never touched.

    No trust or permission plumbing is needed: a bare scratch dir triggers no
    trust prompt, and pi runs tools without per-call approval in one-shot mode.
    """

    name = "pi"

    def build(self, t: dict, scratch: str) -> tuple[list[str], dict]:
        cfg = self.cfg
        self._prompt = self.full_prompt(t)  # only used for token estimation
        agent_dir = os.path.join(scratch, ".pi-agent")
        os.makedirs(agent_dir, exist_ok=True)
        # self-contained: pi reads ONLY this file, so no user-model bleed.
        # maxTokens mirrors an explicit --max-tokens; otherwise pi uses its
        # own default. When --pi-thinking is set, declare reasoning + the
        # qwen-chat-template compat so pi maps the level to the Qwen wire
        # switch (chat_template_kwargs {enable_thinking: level != "off",
        # preserve_thinking: true}); default (unset) keeps the wire exactly
        # as before the flag existed.
        model_entry = {"id": cfg.model,
                       # honor a declared window so pi compacts like the
                       # endpoint actually allows; 262144 is the historical
                       # assumption for the reference deployment
                       "contextWindow": cfg.context_tokens or 262144}
        if cfg.max_tokens is not None:
            model_entry["maxTokens"] = cfg.max_tokens
        if cfg.pi_thinking:
            model_entry["reasoning"] = True
            model_entry["compat"] = {"thinkingFormat": "qwen-chat-template"}
        with open(os.path.join(agent_dir, "models.json"), "w") as f:
            json.dump({"providers": {"llmbench": {
                "baseUrl": cfg.endpoint,
                "api": "openai-completions",
                "apiKey": cfg.api_key,
                "models": [model_entry],
            }}}, f, indent=1)
        cmd = ["pi", "--mode", "json", "--no-session",
               "--provider", "llmbench", "--model", cfg.model,
               "--api-key", cfg.api_key]
        via_stdin = self.stdin_for(t) is not None
        suite_tools = t.get("tools")
        if suite_tools:
            if cfg.pi_tools:
                raise ValueError("--pi-tools cannot be used with tools suite tasks")
            ready_file = os.path.join(scratch, "llmbench-tools-ready")
            if os.path.exists(ready_file):
                os.remove(ready_file)
            with open(os.path.join(agent_dir, "settings.json"), "w") as f:
                json.dump({"retry": {"enabled": False}, "compaction": {"enabled": False}}, f)
            tools_file = os.path.join(scratch, "llmbench-tools.json")
            with open(tools_file, "w") as f:
                json.dump(suite_tools, f)
            extension = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "tools", "pi_tools.ts")
            cmd += ["--no-extensions", "--no-mcp", "--no-skills",
                    "--no-context-files", "--no-prompt-templates",
                    "--extension", extension, "--tools",
                    ",".join(d["function"]["name"] for d in suite_tools)]
        elif t.get("system") and not via_stdin:
            cmd += ["--append-system-prompt", t["system"]]
        if cfg.pi_tools:
            cmd += ["--tools", cfg.pi_tools]
        if cfg.pi_thinking:
            cmd += ["--thinking", cfg.pi_thinking]
        if not via_stdin:
            cmd += ["--", t["prompt"]]
        env = dict(os.environ)
        env["PI_CODING_AGENT_DIR"] = agent_dir
        if suite_tools:
            env["LLMBENCH_PI_TOOLS_FILE"] = os.path.abspath(tools_file)
            env["LLMBENCH_PI_READY_FILE"] = os.path.abspath(ready_file)
            env["LLMBENCH_PI_SYSTEM"] = t.get("system", "")
        return cmd, env

    def stdin_for(self, t: dict) -> "str | None":
        # the Linux per-argument limit (131072 bytes) bounds argv prompts;
        # pi prepends piped stdin to the first prompt (cli.md). The 96k
        # threshold leaves headroom under the limit for the system prompt
        # and task contract; the system prompt rides inside the stdin text.
        prompt = self.full_prompt(t)
        return prompt if len(prompt) > 96_000 else None

    def parse_line(self, outcome: TaskOutcome, line: str) -> None:
        line = line.strip()
        if not line.startswith("{"):
            return
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            return
        et = ev.get("type")
        if et == "message_start":
            # fresh assistant response: reset the per-response trackers
            outcome._pi_pending_usage = None
            outcome._pi_thinking_buf = ""
            if (ev.get("message") or {}).get("role") == "assistant" \
                    and outcome.ttft_model_s is None:
                outcome.ttft_model_s = time.monotonic()
        elif et == "message_update":
            u = ev.get("usage") or {}
            if _pi_usage_present(u):
                outcome._pi_pending_usage = u
            nested = ev.get("assistantMessageEvent") or {}
            kind = nested.get("type")
            if not (getattr(outcome, "_pi_tools_mode", False) and getattr(outcome, "_pi_first_response", False)):
                if kind in ("thinking_delta", "text_delta") and nested.get("delta"):
                    now = time.monotonic()
                    if kind == "thinking_delta":
                        outcome._pi_thinking_deltas = getattr(outcome, "_pi_thinking_deltas", 0) + 1
                        if not hasattr(outcome, "_pi_first_reasoning_at"):
                            outcome._pi_first_reasoning_at = now
                        outcome._pi_text_last = None
                    else:
                        outcome._pi_text_deltas = getattr(outcome, "_pi_text_deltas", 0) + 1
                        if not hasattr(outcome, "_pi_first_text_at"):
                            outcome._pi_first_text_at = now
                        last = getattr(outcome, "_pi_text_last", None)
                        index = nested.get("contentIndex")
                        if last is not None and last[0] == index and now > last[1]:
                            outcome._pi_text_seconds = getattr(outcome, "_pi_text_seconds", 0.0) + now - last[1]
                            outcome._pi_text_intervals = getattr(outcome, "_pi_text_intervals", 0) + 1
                        outcome._pi_text_last = (index, now)
                elif kind in ("text_start", "text_end", "thinking_start", "thinking_end",
                              "toolcall_start", "toolcall_delta", "toolcall_end"):
                    outcome._pi_text_last = None
            if (getattr(outcome, "_pi_tools_mode", False)
                    and not getattr(outcome, "_pi_first_response", False)
                    and nested.get("type") == "toolcall_delta"):
                raw = getattr(outcome, "_pi_raw_args", {})
                index = nested.get("contentIndex")
                raw[index] = raw.get(index, "") + nested.get("delta", "")
                outcome._pi_raw_args = raw
            if nested.get("type") == "thinking_delta":
                # fallback accumulator; the message_end thinking block (when
                # present) is authoritative and preferred
                outcome._pi_thinking_buf += nested.get("delta", "")
        elif et == "message_end":
            outcome._pi_text_last = None
            m = ev.get("message") or {}
            if m.get("role") != "assistant":
                return
            if getattr(outcome, "_pi_tools_mode", False):
                if getattr(outcome, "_pi_first_response", False):
                    return
                outcome._pi_first_response = True
                if m.get("stopReason") in ("error", "aborted"):
                    outcome.error = m.get("errorMessage") or "pi model response failed"
                    return
                outcome.finish_reason = m.get("stopReason")
                for index, block in enumerate(m.get("content") or []):
                    if block.get("type") == "text":
                        outcome.text += block.get("text", "")
                    elif block.get("type") == "thinking":
                        outcome.reasoning += block.get("thinking") or block.get("text") or ""
                    elif block.get("type") == "toolCall":
                        args = block.get("arguments", {})
                        raw = getattr(outcome, "_pi_raw_args", {}).get(index)
                        if raw is not None:
                            try:
                                args = json.loads(raw) if raw.strip() else {}
                            except json.JSONDecodeError:
                                args = {"_raw": raw}
                        elif block.get("argumentsError"):
                            args = {"_raw": block["argumentsError"]}
                        outcome.tool_calls.append({"id": block.get("id"),
                                                   "name": block.get("name"), "args": args})
                u = m.get("usage")
                if not _pi_usage_present(u):
                    u = getattr(outcome, "_pi_pending_usage", None)
                if _pi_usage_present(u):
                    outcome.prompt_tokens = sum(u.get(k, 0) for k in ("input", "cacheRead", "cacheWrite"))
                    outcome.completion_tokens = u.get("output")
                    outcome.token_source = "server"
                else:
                    outcome._pi_usage_missing = True
                return
            if m.get("stopReason") in ("error", "aborted"):
                outcome.error = m.get("errorMessage") or "pi model response failed"
                return
            # per-response cumulative usage: prefer the authoritative
            # message_end.message.usage, else the last message_update.usage
            u = m.get("usage")
            if not _pi_usage_present(u):
                u = getattr(outcome, "_pi_pending_usage", None)
            if _pi_usage_present(u):
                outcome.prompt_tokens = (outcome.prompt_tokens or 0) \
                    + sum(u.get(k, 0) for k in ("input", "cacheRead", "cacheWrite"))
                outcome.completion_tokens = (outcome.completion_tokens or 0) \
                    + u.get("output", 0)
                outcome.token_source = "server"
            else:
                outcome._pi_usage_missing = True
            blocks = m.get("content") or []
            text = "".join(b.get("text", "") for b in blocks
                           if isinstance(b, dict) and b.get("type") == "text")
            if text:
                outcome.text = text
                outcome.finish_reason = m.get("stopReason") or "stop"
            think = "".join((b.get("thinking") or b.get("text") or "")
                             for b in blocks
                             if isinstance(b, dict)
                             and b.get("type") == "thinking") \
                or outcome._pi_thinking_buf
            if think.strip():
                outcome.reasoning = ((outcome.reasoning + "\n\n" + think.strip())
                                     if outcome.reasoning else think.strip())
            outcome.events.append({"event": "assistant_message_end",
                                   "stopReason": m.get("stopReason")})
        elif et == "turn_end":
            for tr in (ev.get("toolResults") or [])[:10]:
                outcome.events.append({
                    "event": "tool_result",
                    "toolName": tr.get("toolName"),
                    "isError": tr.get("isError")})
        elif et in ("agent_end", "agent_settled"):
            # agent_settled is the true terminal (auto-retry/compaction can
            # follow agent_end) — the process exit still closes the run
            outcome.events.append({"event": et, "aborted": ev.get("aborted")})

    def finalize(self, outcome: TaskOutcome) -> None:
        outcome.text = outcome.text.strip()
        if getattr(outcome, "_pi_usage_missing", False):
            outcome.prompt_tokens = outcome.completion_tokens = outcome.total_tokens = None
        super().finalize(outcome)
        if (getattr(outcome, "_pi_tools_mode", False)
                and not getattr(outcome, "_pi_tools_ready", False) and not outcome.error):
            outcome.error = "pi benchmark extension or tool selection not ready"
        if not outcome.text and not outcome.tool_calls and not outcome.error:
            outcome.error = "no assistant message received"


class OpenCodeBackend(CliBackend):
    """opencode run --format json — JSONL session events with tool calls.

    Passes a provider overlay through OPENCODE_CONFIG_CONTENT and selects
    it explicitly. Standalone mode avoids using a pre-existing server.
    """

    name = "opencode"

    def build(self, t: dict, scratch: str) -> tuple[list[str], dict]:
        cfg = self.cfg
        self._prompt = self.full_prompt(t)  # only used for token estimation
        # Supply an ephemeral config overlay without modifying OpenCode files.
        config = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"llmbench/{cfg.model}",
            "providers": {
                "llmbench": {
                    "package": "@opencode/ai/providers/openai-compatible",
                    "name": "llmbench",
                    "settings": {
                        "baseURL": cfg.endpoint,
                        "apiKey": "{env:LLMBENCH_OPENCODE_API_KEY}",
                    },
                    "models": {
                        cfg.model: {
                            "name": cfg.model,
                            "limit": {
                                "context": cfg.context_tokens or 131072,
                                "output": min(8192, (cfg.context_tokens or 131072) // 4),
                            },
                        }
                    },
                }
            },
        }

        cmd = [
            "opencode", "run", "--standalone", "--format", "json", "--auto", "--archived",
            "--model", f"llmbench/{cfg.model}",
        ]
        via_stdin = self.stdin_for(t) is not None
        if t.get("system") and not via_stdin:
            # opencode has no --append-system-prompt; prepend to prompt
            cmd += [f"{t['system']}\n\n{t['prompt']}"]
        elif not via_stdin:
            cmd += [t["prompt"]]

        env = dict(os.environ)
        env["XDG_CONFIG_HOME"] = scratch
        env["OPENCODE_CONFIG_PROJECT_DISABLE"] = "true"
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
        env["LLMBENCH_OPENCODE_API_KEY"] = cfg.api_key
        return cmd, env

    def stdin_for(self, t: dict) -> "str | None":
        prompt = self.full_prompt(t)
        return prompt if len(prompt) > 96_000 else None

    def parse_line(self, outcome: TaskOutcome, line: str) -> None:
        line = line.strip()
        if not line.startswith("{"):
            # opencode's bash wrapper prints "Loading env: ..." to stdout;
            # skip it so it doesn't contaminate the model response text.
            return
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            return
        et = ev.get("type")
        if et == "error":
            outcome.error = f"opencode error: {ev.get('error', ev)}"
        elif et == "text":
            text = (ev.get("part") or {}).get("text", "")
            if text:
                outcome.text += text
                outcome.finish_reason = "stop"
            if outcome.ttft_model_s is None:
                outcome.ttft_model_s = time.monotonic()
        elif et == "tool_use":
            part = ev.get("part") or {}
            tool_name = part.get("tool", "?")
            state = part.get("state") or {}
            outcome.events.append({
                "event": "tool_use",
                "tool": tool_name,
                "status": state.get("status"),
            })
        elif et == "step_finish":
            part = ev.get("part") or {}
            toks = part.get("tokens") or {}
            cache = toks.get("cache") or {}
            # Accumulate tokens across steps
            outcome.prompt_tokens = (outcome.prompt_tokens or 0) \
                + toks.get("input", 0) \
                + cache.get("read", 0) \
                + cache.get("write", 0)
            outcome.completion_tokens = (outcome.completion_tokens or 0) \
                + toks.get("output", 0)
            outcome.token_source = "server"
            reason = part.get("reason", "")
            if reason:
                outcome.finish_reason = reason

    def finalize(self, outcome: TaskOutcome) -> None:
        outcome.text = outcome.text.strip()
        super().finalize(outcome)
        if not outcome.text and not outcome.error:
            outcome.error = "no text response received"


@dataclass(frozen=True)
class BackendSpec:
    """One BACKEND_REGISTRY row: how to construct the backend plus the
    per-backend CLI flags to register (names follow the --<backend>-<key>
    convention and surface as the underscored RunConfig field of the same
    name). Adding a backend = one class + one row here."""
    factory: Callable[["RunConfig"], object]
    flags: tuple = ()  # (arg name, default, help)


BACKEND_REGISTRY: dict[str, BackendSpec] = {
    "api": BackendSpec(factory=lambda cfg: ApiBackend(
        cfg.endpoint, cfg.model, api_key=cfg.api_key, max_tokens=cfg.max_tokens,
        temperature=cfg.temperature, timeout=cfg.timeout)),
    "dsh": BackendSpec(factory=lambda cfg: DshBackend(cfg), flags=(
        ("--dsh-api-key-env", "MY_GATEWAY_API_KEY",
         "env var name dsh's per-run provider reads the API key from"),)),
    "codex": BackendSpec(factory=lambda cfg: CodexBackend(cfg), flags=(
        ("--codex-provider", os.environ.get("LLMBENCH_CODEX_PROVIDER", "vllm"),
         "codex model_providers entry name (default: vllm)"),)),
    "claude": BackendSpec(factory=lambda cfg: ClaudeBackend(cfg)),
    "opencode": BackendSpec(factory=lambda cfg: OpenCodeBackend(cfg)),
    "pi": BackendSpec(factory=lambda cfg: PiBackend(cfg), flags=(
        ("--pi-tools", "",
         "pin pi's toolset to this comma-separated allowlist "
         "(default: pi's full default toolset)"),
        ("--pi-thinking", "",
         "pi thinking level (off|minimal|low|medium|high|xhigh|max); on "
         "qwen-style vLLM models the level maps to enable_thinking "
         "(off=off, other=on); default: model default"),)),
}
BACKENDS = list(BACKEND_REGISTRY)  # all known backends


def build_backend(cfg: "RunConfig"):
    try:
        spec = BACKEND_REGISTRY[cfg.backend]
    except KeyError:
        raise SystemExit(f"unknown backend '{cfg.backend}'")
    return spec.factory(cfg)


# ---------------------------------------------------------------------------
# benchmark suites — all tasks are original and deterministic (no downloads)
# ---------------------------------------------------------------------------

def task(id: str, prompt: str, verify: dict, **meta) -> dict:
    return {"id": id, "suite": id.split("/")[0], "prompt": prompt,
            "verify": verify, **meta}


def _json_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def task_fingerprint(t: dict) -> str:
    definition = dict(t)
    verify = t["verify"]
    cmd = verify.get("cmd")
    if verify["type"] == "run" and isinstance(cmd, list) and cmd and cmd[0] == sys.executable:
        definition["verify"] = {**verify, "cmd": ["$PYTHON", *cmd[1:]]}
    return _json_digest({"scoring_revision": SCORING_REVISION, "task": definition})


def workload_manifest(tasks: list[dict]) -> dict:
    manifest = {"scoring_revision": SCORING_REVISION,
                "tasks": {t["id"]: task_fingerprint(t) for t in sorted(tasks, key=lambda t: t["id"])}}
    return {**manifest, "fingerprint": _json_digest(manifest)}


CONTRACT = (
    "\n\nShow your work briefly if needed. End your final reply with exactly one "
    "line in the form: ANSWER: <value>"
)

CODE_CONTRACT = (
    "\n\nWrite your complete solution to a file named solution.py in the current "
    "working directory (if you cannot write files, provide the complete solution "
    "as ONE ```python fenced code block instead). The file must contain the "
    "function(s) (imports allowed)."
)

SMOKE_TASKS: list[dict] = [
    task("smoke/pong", "Reply with the single word: pong",
         {"type": "exact", "value": "pong"}),
    task("smoke/math-1", "What is 17 * 24?" + CONTRACT,
         {"type": "math", "value": 408}),
    task("smoke/math-2",
         "A train leaves at 09:15 and travels for 2 hours and 40 minutes. "
         "At what time (24h, HH:MM) does it arrive?" + CONTRACT,
         {"type": "answer", "value": "11:55"}),
]

# --- reasoning ---------------------------------------------------------------

REASONING_TASKS: list[dict] = [
    task("reasoning/heads-legs",
         "A farm has only chickens and rabbits. Together they have 35 heads and "
         "94 legs. How many rabbits are there?" + CONTRACT,
         {"type": "math", "value": 12}),
    task("reasoning/markdown-up",
         "A $40 jacket is first marked up by 25%, and then the sale price is "
         "discounted by 20%. What is the final price in dollars?" + CONTRACT,
         {"type": "math", "value": 40}),
    task("reasoning/knights-knaves",
         "On an island every inhabitant is either a knight (always tells the "
         "truth) or a knave (always lies). A says: 'B is a knave.' B says: "
         "'A and I are of the same type.' Who is the knight?" + CONTRACT,
         {"type": "answer", "value": "A", "compact": True}),
    task("reasoning/syllogism",
         "All bloops are razzles. All razzles are lazzies. Must all bloops "
         "definitely be lazzies? Answer yes or no." + CONTRACT,
         {"type": "answer", "value": "yes", "compact": True}),
    task("reasoning/sequence",
         "What number comes next in the sequence: 2, 6, 12, 20, 30, ... ?"
         + CONTRACT,
         {"type": "math", "value": 42}),
    task("reasoning/wet-ground",
         "If it rains, then the ground gets wet. You observe that the ground "
         "is wet. Does it follow necessarily that it rained? Answer yes or no."
         + CONTRACT,
         {"type": "answer", "value": "no", "compact": True}),
    task("reasoning/pipes",
         "Pipe A alone fills a tank in 6 hours; pipe B alone fills it in 3 hours. "
         "With both pipes open, how many hours does it take to fill the empty "
         "tank?" + CONTRACT,
         {"type": "math", "value": 2}),
    task("reasoning/pages",
         "A book has 300 pages. On day 1 you read a quarter of the book. On "
         "day 2 you read a third of what remained. How many pages are left?"
         + CONTRACT,
         {"type": "math", "value": 150}),
]

# --- spatial (seeded generators, answers computed in code) --------------------

def _scene(seed: int, n: int = 6):
    rnd = random.Random(seed)
    shapes, colors, sizes = ["cube", "sphere", "cylinder"], ["red", "blue", "gray", "green"], ["small", "large"]
    cells = [(c, r) for c in (1, 2, 3) for r in (1, 2, 3)]
    objs = [{"col": c, "row": r, "shape": rnd.choice(shapes),
             "color": rnd.choice(colors), "size": rnd.choice(sizes)}
            for (c, r) in rnd.sample(cells, n)]
    desc = (f"On a 3x3 table there are {n} objects. Columns are numbered 1-3 "
            f"left to right, rows 1-3 front to back.\n"
            + "".join(f"Object {i}: a {o['size']} {o['color']} {o['shape']} "
                       f"at column {o['col']}, row {o['row']}.\n"
                       for i, o in enumerate(objs, 1)))
    return objs, desc.strip()


def _gen_scene_count() -> tuple[str, str, int]:
    from collections import Counter
    for seed in range(101, 400):
        objs, desc = _scene(seed)
        cnt = Counter((o["color"], o["shape"]) for o in objs)
        for (color, shape), n in cnt.items():
            if n >= 2:
                return desc, f"How many {color} {shape}s are on the table?", n
    raise RuntimeError("scene gen failed")


def _gen_scene_compare() -> tuple[str, str, str]:
    for seed in range(201, 500):
        objs, desc = _scene(seed)
        pairs = [(a, b) for i, a in enumerate(objs) for b in objs[i + 1:]
                 if a["size"] != b["size"]]
        if pairs:
            a, b = pairs[0]
            return desc, (f"Object A is at column {a['col']}, row {a['row']}. "
                           f"Object B is at column {b['col']}, row {b['row']}. "
                           f"Which one is larger, A or B?"), ("A" if a["size"] == "large" else "B")
    raise RuntimeError("scene gen failed")


def _gen_scene_right() -> tuple[str, str, int]:
    from collections import Counter
    for seed in range(301, 600):
        objs, desc = _scene(seed)
        cnt = Counter((o["color"], o["shape"]) for o in objs)
        for (color, shape), n in cnt.items():
            if n == 1:
                target = next(o for o in objs if o["color"] == color and o["shape"] == shape)
                n_right = sum(1 for o in objs if o is not target
                              and o["row"] == target["row"] and o["col"] > target["col"])
                return desc, (f"How many objects are in the same row as the "
                               f"{color} {shape} and strictly to its right?"), n_right
    raise RuntimeError("scene gen failed")


def _bfs(grid: list[str]):
    from collections import deque
    start = goal = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "S":
                start = (r, c)
            if ch == "G":
                goal = (r, c)
    came = {start: None}
    q = deque([start])
    moves = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        for mv, (dr, dc) in moves.items():
            nxt = (cur[0] + dr, cur[1] + dc)
            r, c = nxt
            if (0 <= r < len(grid) and 0 <= c < len(grid[0])
                    and grid[r][c] not in "#S" and nxt not in came):
                came[nxt] = (cur, mv)
                q.append(nxt)
    if goal not in came:
        raise RuntimeError(f"grid unsolvable: {grid}")
    path: list[str] = []
    node = goal
    while came[node] is not None:
        prev, mv = came[node]
        path.append(mv)
        node = prev
    path.reverse()
    return len(path), "".join(path)


GRID_B = ["S....", ".###.", ".#.#.", ".###.", "....G"]
_GRID_LEN, _GRID_PATH = _bfs(GRID_B)
_GRID_TEXT = "\n".join(GRID_B) + (
    "\n\nS is the start, G is the goal, # are walls, . are free cells. "
    "You may move one cell up (U), down (D), left (L) or right (R) per move."
)


def _mapwalk_trace():
    x = y = 0
    facing = "north"
    rot = {"north": "east", "east": "south", "south": "west", "west": "north"}
    def fwd(n):
        nonlocal x, y
        x += {"east": n, "west": -n}.get(facing, 0)
        y += {"north": n, "south": -n}.get(facing, 0)
    fwd(2)
    facing = rot[facing]
    fwd(3)
    facing = {"north": "south", "south": "north", "east": "west", "west": "east"}[facing]
    fwd(1)
    return f"{x},{y},{facing}"


MAPWALK_ANSWER = _mapwalk_trace()

_sc_count, _sc_compare, _sc_right = (_gen_scene_count(), _gen_scene_compare(),
                                      _gen_scene_right())

SPATIAL_TASKS: list[dict] = [
    task("spatial/scene-count", _sc_count[0] + "\n\n" + _sc_count[1] + CONTRACT,
         {"type": "math", "value": _sc_count[2]}),
    task("spatial/scene-compare", _sc_compare[0] + "\n\n" + _sc_compare[1] + CONTRACT,
         {"type": "answer", "value": _sc_compare[2], "compact": True}),
    task("spatial/scene-right", _sc_right[0] + "\n\n" + _sc_right[1] + CONTRACT,
         {"type": "math", "value": _sc_right[2]}),
    task("spatial/grid-length",
         _GRID_TEXT + f"\n\nWhat is the minimum number of moves from S to G?"
         + CONTRACT,
         {"type": "math", "value": _GRID_LEN}),
    task("spatial/grid-path",
         _GRID_TEXT + (
             "\n\nGive ONE shortest path from S to G as a string of moves "
             "using U, D, L, R (e.g. DRRU) with no spaces." + CONTRACT),
         {"type": "gridpath", "grid": GRID_B, "expect_len": _GRID_LEN}),
    task("spatial/mapwalk",
         "You start at position (0, 0) facing north. Perform these moves in "
         "order: move forward 2; turn right; move forward 3; turn around; move "
         "forward 1. Coordinates: east increases x, north increases y. Give "
         "your final position and facing as x,y,compass (e.g. 2,3,north)."
         + CONTRACT,
         {"type": "answer", "value": MAPWALK_ANSWER, "compact": True}),
    task("spatial/arrow-rotate",
         "Rotate each of these directions by 90 degrees clockwise: north, "
         "west, south. Give the three resulting directions separated by commas "
         "(e.g. east,north,west)." + CONTRACT,
         {"type": "answer", "value": "east,north,west", "compact": True}),
    task("spatial/cube-stack",
         "A sculpture is built from unit cubes. The bottom layer is a 3x3 "
         "square grid of cubes with the center cube missing. On top of it, a "
         "2x2 square layer of cubes sits centered on the bottom layer. How many "
         "unit cubes are used in total?" + CONTRACT,
         {"type": "math", "value": 12}),
]

# --- instruction following ----------------------------------------------------

IFEVAL_TASKS: list[dict] = [
    task("ifeval/sentences-keyword",
         "Write a short description of a lighthouse. Use exactly 2 sentences, "
         "and the word 'battery' must appear in your text.",
         {"type": "constraints", "checks": [
             {"type": "sentences", "count": 2},
             {"type": "include_all", "words": ["battery"]}]}),
    task("ifeval/five-words",
         "Name one color of the rainbow. Respond with exactly 5 words, no "
         "more, no less.",
         {"type": "constraints", "checks": [
             {"type": "words", "count": 5}]}),
    task("ifeval/json-only",
         "Respond with ONLY a JSON object (no code fences, no extra text) "
         "describing a fictional pet, with keys: \"name\" (string), \"age\" "
         "(integer), \"hobbies\" (list of exactly 3 strings).",
         {"type": "constraints", "checks": [
             {"type": "json", "shape": {
                 "name": "str", "age": "int",
                 "hobbies": {"type": "list", "len": 3, "items": "str"}}}]}),
    task("ifeval/include-exclude",
         "Write one sentence about a project launch. You must include the "
         "words 'alpha', 'beta' and 'gamma' in that sentence. Do NOT use the "
         "word 'delta' anywhere.",
         {"type": "constraints", "checks": [
             {"type": "include_all", "words": ["alpha", "beta", "gamma"]},
             {"type": "exclude_any", "words": ["delta"]}]}),
    task("ifeval/no-commas",
         "Write a definition of a bridge in at most 3 sentences. Do not use "
         "any commas in your entire reply.",
         {"type": "constraints", "checks": [
             {"type": "sentences", "max": 3},
             {"type": "no_chars", "chars": ","}]}),
    task("ifeval/bullet-lines",
         "List 4 tips for sleeping well. Each tip must be on its own line and "
         "every line must start with '- ' (a dash and a space).",
         {"type": "constraints", "checks": [
             {"type": "lines", "count": 4, "prefix": "- "}]}),
    task("ifeval/all-caps",
         "Shout the word 'fire' twice. Write only in uppercase letters (no "
         "lowercase letters at all), and use at most 4 words.",
         {"type": "constraints", "checks": [
             {"type": "case", "mode": "upper"},
             {"type": "words", "max": 4}]}),
    task("ifeval/first-line-number",
         "Write a summary of any movie you know. The very first line must be "
         "exactly 'SUMMARY:' and your text must contain the number 42.",
         {"type": "constraints", "checks": [
             {"type": "first_line", "line": "SUMMARY:"},
             {"type": "include_all", "words": ["42"]}]}),
]

# --- coding (unit-test verified) ----------------------------------------------

def _ct(name: str, prompt: str, tests: str) -> dict:
    return task(f"coding/{name}", prompt + CODE_CONTRACT,
                {"type": "code", "tests": tests})


CODING_TASKS: list[dict] = [
    _ct("anagram",
         "Write a Python function is_anagram(a: str, b: str) -> bool that "
         "returns True when `a` and `b` contain the same letters (anagrams). "
         "Ignore case and ignore all non-letter characters. Examples: "
         "is_anagram('listen', 'silent') is True; is_anagram('hello', 'world') "
         "is False.",
         """import unittest
from solution import is_anagram

class Test(unittest.TestCase):
    def test_basic(self):
        self.assertTrue(is_anagram("listen", "silent"))
    def test_case_and_spaces(self):
        self.assertTrue(is_anagram("Dormitory", "Dirty Room"))
    def test_false(self):
        self.assertFalse(is_anagram("hello", "world"))
    def test_empty(self):
        self.assertTrue(is_anagram("", ""))
    def test_digits_ignored(self):
        self.assertTrue(is_anagram("a1b2", "ba"))
"""),
    _ct("roman",
         "Write a Python function parse_roman(s: str) -> int that converts a "
         "Roman numeral string (values 1..3999, uppercase) to an integer. "
         "Example: parse_roman('MCMXCIV') is 1994.",
         """import unittest
from solution import parse_roman

class Test(unittest.TestCase):
    def test_one(self):
        self.assertEqual(parse_roman("I"), 1)
    def test_9(self):
        self.assertEqual(parse_roman("IX"), 9)
    def test_40(self):
        self.assertEqual(parse_roman("XL"), 40)
    def test_59(self):
        self.assertEqual(parse_roman("LIX"), 59)
    def test_1994(self):
        self.assertEqual(parse_roman("MCMXCIV"), 1994)
    def test_3999(self):
        self.assertEqual(parse_roman("MMMCMXCIX"), 3999)
    def test_444(self):
        self.assertEqual(parse_roman("CDXLIV"), 444)
"""),
    _ct("merge-intervals",
         "Write a Python function merge_intervals(intervals: list) -> list that "
         "takes a list of [start, end] intervals (ints) and returns the "
         "merged, non-overlapping intervals sorted by start. Intervals that "
         "touch (e.g. [1,4] and [4,5]) merge. Example: "
         "merge_intervals([[1,3],[2,6],[8,10]]) is [[1,6],[8,10]].",
         """import unittest
from solution import merge_intervals

class Test(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(merge_intervals([[1, 3], [2, 6], [8, 10]]), [[1, 6], [8, 10]])
    def test_touching(self):
        self.assertEqual(merge_intervals([[1, 4], [4, 5]]), [[1, 5]])
    def test_single(self):
        self.assertEqual(merge_intervals([[5, 9]]), [[5, 9]])
    def test_all_merge(self):
        self.assertEqual(merge_intervals([[1, 5], [2, 3], [4, 9]]), [[1, 9]])
    def test_none_overlapping(self):
        self.assertEqual(merge_intervals([[1, 2], [4, 5]]), [[1, 2], [4, 5]])
"""),
    _ct("moving-average",
         "Write a Python function moving_average(nums: list, k: int) -> list "
         "that returns the moving average of a sliding window of size k over "
         "the input list of numbers. If len(nums) < k return []. Values may be "
         "floats. Example: moving_average([1,2,3,4], 2) is [1.5, 2.5, 3.5].",
         """import unittest
from solution import moving_average

class Test(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])
    def test_window3(self):
        res = moving_average([1, 3, 5, 7, 9], 3)
        self.assertEqual(len(res), 3)
        for got, want in zip(res, [3.0, 5.0, 7.0]):
            self.assertAlmostEqual(got, want)
    def test_k1(self):
        self.assertEqual(moving_average([5, 6], 1), [5.0, 6.0])
    def test_too_short(self):
        self.assertEqual(moving_average([1, 2], 3), [])
    def test_k_equals_len(self):
        self.assertEqual(moving_average([1, 2, 3], 3), [2.0])
"""),
    _ct("parentheses",
         "Write a Python function valid_parentheses(s: str) -> bool that "
         "returns True if the string of round, square and curly brackets is "
         "properly balanced and nested. Example: valid_parentheses('([{}])') "
         "is True; valid_parentheses('([)]') is False. The empty string is "
         "valid.",
         """import unittest
from solution import valid_parentheses

class Test(unittest.TestCase):
    def test_ok(self):
        self.assertTrue(valid_parentheses("()"))
    def test_mixed(self):
        self.assertTrue(valid_parentheses("({[]})"))
    def test_wrong_order(self):
        self.assertFalse(valid_parentheses("([)]"))
    def test_unbalanced(self):
        self.assertFalse(valid_parentheses("((("))
    def test_empty(self):
        self.assertTrue(valid_parentheses(""))
    def test_close_first(self):
        self.assertFalse(valid_parentheses(")"))
"""),
    _ct("flatten",
         "Write a Python function flatten(x: list) -> list that recursively "
         "flattens arbitrarily nested lists (tuples are not present in the "
         "input). Example: flatten([1, [2, [3, [4]]], 5]) is [1, 2, 3, 4, 5]. "
         "Empty nested lists contribute nothing.",
         """import unittest
from solution import flatten

class Test(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(flatten([1, [2, [3, [4]]], 5]), [1, 2, 3, 4, 5])
    def test_flat(self):
        self.assertEqual(flatten([1, 2, 3]), [1, 2, 3])
    def test_empty_inner(self):
        self.assertEqual(flatten([[], [1], []]), [1])
    def test_all_empty(self):
        self.assertEqual(flatten([]), [])
    def test_strings(self):
        self.assertEqual(flatten(["a", ["b", ["c"]]]), ["a", "b", "c"])
"""),
    _ct("caesar",
         "Write a Python function caesar_cipher(text: str, shift: int) -> str "
         "that shifts every lowercase letter a-z forward by `shift` positions "
         "(wrapping around), leaving all other characters unchanged. The shift "
         "may be larger than 26. Non-lowercase letters are never modified. "
         "Example: caesar_cipher('abc', 1) is 'bcd' and caesar_cipher('xyz', 3) "
         "is 'abc'.",
         """import unittest
from solution import caesar_cipher

class Test(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(caesar_cipher("abc", 1), "bcd")
    def test_wrap(self):
        self.assertEqual(caesar_cipher("xyz", 3), "abc")
    def test_large_shift(self):
        self.assertEqual(caesar_cipher("a", 27), "b")
    def test_non_lower_untouched(self):
        self.assertEqual(caesar_cipher("Abc 123!", 1), "Acd 123!")
    def test_zero(self):
        self.assertEqual(caesar_cipher("hello", 0), "hello")
    def test_punctuation_kept(self):
        self.assertEqual(caesar_cipher("zoo, zoo!", 1), "app, app!")
"""),
    _ct("top-k",
         "Write a Python function top_k_frequent(nums: list, k: int) -> list "
         "that returns the k most frequent numbers in `nums`, in decreasing "
         "order of frequency; ties are broken by first appearance in `nums`. "
         "Example: top_k_frequent([1,1,2,2,3], 2) is [1, 2].",
         """import unittest
from solution import top_k_frequent

class Test(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(top_k_frequent([1, 1, 2, 2, 3], 2), [1, 2])
    def test_tie_first_seen(self):
        self.assertEqual(top_k_frequent([4, 2, 2, 1, 4], 2), [4, 2])
    def test_all_distinct(self):
        self.assertEqual(top_k_frequent([7, 8, 9], 2), [7, 8])
    def test_single(self):
        self.assertEqual(top_k_frequent([5], 1), [5])
    def test_k_3(self):
        self.assertEqual(top_k_frequent([3, 3, 2, 2, 1], 3), [3, 2, 1])
"""),
]

# --- tool calling (api backend) -----------------------------------------------

def tool_def(name: str, desc: str, props: dict, required: list) -> dict:
    return {"type": "function",
            "function": {"name": name, "description": desc,
                         "parameters": {"type": "object", "properties": props,
                                        "required": required}}}


T_WEATHER = tool_def("get_weather", "Get the current weather for a city",
                     {"city": {"type": "string", "description": "city name"}},
                     ["city"])
T_CALC = tool_def("calculate", "Evaluate an arithmetic expression",
                  {"expression": {"type": "string",
                                   "description": "arithmetic expression, e.g. '128*46'"}},
                  ["expression"])
T_SEARCH = tool_def("search_web", "Search the web for information",
                    {"query": {"type": "string", "description": "search query"}},
                    ["query"])
T_EMAIL = tool_def("send_email", "Send an email message",
                   {"to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"}},
                   ["to", "subject", "body"])
T_BOOK = tool_def("create_reservation", "Create a restaurant reservation",
                  {"name": {"type": "string"},
                   "date": {"type": "string", "description": "date, YYYY-MM-DD"},
                   "guests": {"type": "integer"}},
                  ["name", "date", "guests"])
T_STOCK = tool_def("get_stock_price", "Get the current price of a stock",
                   {"symbol": {"type": "string", "description": "ticker symbol"}},
                   ["symbol"])

TOOL_SYSTEM = ("You have tools available. You MUST use the appropriate tool(s) "
               "to fulfill the user's request — call the tool(s) with the "
               "correct arguments instead of answering from memory or with "
               "plain text.")

TOOLS_TASKS: list[dict] = [
    task("tools/weather", "What is the weather like in Tokyo?",
         {"type": "toolcall", "calls": [
             {"name": "get_weather", "args_subset": {"city": "tokyo"}}]},
         system=TOOL_SYSTEM, tools=[T_WEATHER]),
    task("tools/calc-eval", "What is 128 * 46?",
         {"type": "toolcall", "calls": [
             {"name": "calculate",
              "args_eval": {"key": "expression", "expect": 5888}}]},
         system=TOOL_SYSTEM, tools=[T_CALC]),
    task("tools/search", "Search the web for the latest stable Python release.",
         {"type": "toolcall", "calls": [{"name": "search_web"}]},
         system=TOOL_SYSTEM, tools=[T_SEARCH]),
    task("tools/email", "Email alice@example.com with subject 'Meeting moved' "
                        "and body 'The meeting is now at 3pm.'.",
         {"type": "toolcall", "calls": [
             {"name": "send_email",
              "args_subset": {"to": "alice@example.com",
                              "subject": "Meeting moved",
                              "body": "The meeting is now at 3pm."}}]},
         system=TOOL_SYSTEM, tools=[T_EMAIL]),
    task("tools/booking", "Book a table for 4 under the name 'Bob Stone' on "
                         "2026-08-14.",
         {"type": "toolcall", "calls": [
             {"name": "create_reservation",
              "args_subset": {"name": "bob stone", "date": "2026-08-14",
                              "guests": 4}}]},
         system=TOOL_SYSTEM, tools=[T_BOOK]),
    task("tools/multi", "What's the weather in Paris, and what is 15 percent of 240?",
         {"type": "toolcall", "min_calls": 2, "calls": [
             {"name": "get_weather", "args_subset": {"city": "paris"}},
             {"name": "calculate", "args_eval": {"key": "expression", "expect": 36}}]},
         system=TOOL_SYSTEM, tools=[T_WEATHER, T_CALC]),
    task("tools/no-call-needed",
         "What is 7 * 8? (You know this one — no lookup needed.)" + CONTRACT,
         {"type": "toolcall", "no_calls": True, "answer": 56, "numeric": True},
         system=("You have tools available, but you may also answer directly "
                 "when no tool is needed."),
         tools=[T_WEATHER]),
    task("tools/two-stocks", "Get the current prices of AAPL and MSFT.",
         {"type": "toolcall", "min_calls": 2, "calls": [
             {"name": "get_stock_price", "args_subset": {"symbol": "aapl"}},
             {"name": "get_stock_price", "args_subset": {"symbol": "msft"}}]},
         system=TOOL_SYSTEM, tools=[T_STOCK]),
]

# --- agentic (CLI backends: real shell + file access) -----------------------

CLI_BACKENDS = ["dsh", "codex", "claude", "opencode", "pi"]

BUGGY_PY = '''def double_total(nums):
    total = 0
    for n in nums:
        total += n
    return total
'''

BUGGY_TESTS = '''import unittest
from buggy import double_total


class Test(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(double_total([1, 2, 3]), 12)

    def test_empty(self):
        self.assertEqual(double_total([]), 0)

    def test_negative(self):
        self.assertEqual(double_total([-1, 2, -3]), -4)


''' + TEST_BOILERPLATE

AGENTIC_TASKS: list[dict] = [
    task("agentic/file-create",
         "Create a file called pong.txt in the current working directory "
         "containing exactly pong (no trailing newline). Then reply with the "
         "file's content.",
         {"type": "file", "path": "pong.txt", "content": "pong"},
         backends=CLI_BACKENDS),
    task("agentic/data-sum",
         "Read data.txt in the current working directory and sum all the "
         "numbers in it. End your final reply with exactly one line in the "
         "form: ANSWER: <value>",
         {"type": "math", "value": 130},
         setup={"data.txt": "3\n14\n15\n92\n6\n"},
         backends=CLI_BACKENDS),
    task("agentic/calc-shell",
         "Use a shell command (for example: python3 -c) in the current working "
         "directory to compute 128*46. Show the command you ran, then end your "
         "final reply with exactly one line in the form: ANSWER: <value>",
         {"type": "math", "value": 5888},
         backends=CLI_BACKENDS),
    task("agentic/poem-words",
         "Write and run a small script in the current working directory that "
         "counts the number of whitespace-separated words in poem.txt. End "
         "your final reply with exactly one line in the form: ANSWER: <value>",
         {"type": "math", "value": 10},
         setup={"poem.txt": "Twinkle twinkle little star\nHow I wonder what you are\n"},
         backends=CLI_BACKENDS),
    task("agentic/fix-bug",
         "tests.py in the current working directory is failing. Read buggy.py "
         "and tests.py, then fix buggy.py so that `python3 tests.py` passes all "
         "tests. Do not modify tests.py. Reply with a one-line summary of the "
         "fix.",
         {"type": "run", "cmd": [sys.executable, "tests.py"], "timeout": 120,
          "expected_tests": _expected_test_count(BUGGY_TESTS),
          "protected_files": {"tests.py": BUGGY_TESTS}},
         setup={"buggy.py": BUGGY_PY, "tests.py": BUGGY_TESTS},
         backends=CLI_BACKENDS),
]

# --- multilingual (prompts in the target language; verifiers language-neutral)

MULLANG_TASKS: list[dict] = [
    task("mullang/zh-arith",
         "小明有 3 个苹果，又买了 5 袋苹果，每袋 4 个。他现在一共有多少个苹果？"
         + CONTRACT,
         {"type": "math", "value": 23}),
    task("mullang/ja-arith",
         "りんごが 7 個、みかんが 8 個あります。合わせていくつですか？"
         + CONTRACT,
         {"type": "math", "value": 15}),
    task("mullang/ko-arith",
         "사과가 6개 있고, 배가 7개 있습니다. 모두 합치면 몇 개입니까?"
         + CONTRACT,
         {"type": "math", "value": 13}),
    task("mullang/ar-math",
         "عندي 7 تفاحات و8 برتقالات. كم المجموع؟ أجب بالرقم الغربي (0-9) في سطر "
         "الإجابة." + CONTRACT,
         {"type": "math", "value": 15}),
    task("mullang/ru-grid",
         _GRID_TEXT + (
             "\n\nДайте КРАЙНЕ КОРОТКИЙ путь от S до G одной строкой ходов "
             "U, D, L, R (например DRRU), без пробелов." + CONTRACT),
         {"type": "gridpath", "grid": GRID_B, "expect_len": _GRID_LEN}),
    task("mullang/de-constraints",
         "Schreibe eine kurze Antwort auf Deutsch. Bedingung: deine Antwort "
         "besteht aus genau zwei Sätzen, und der zweite Satz enthält das Wort "
         "\"Licht\". Thema: ein Leuchtturm bei Nacht.",
         {"type": "constraints",
          "checks": [{"type": "sentences", "count": 2},
                      {"type": "include_all", "words": ["licht"]}]}),
    task("mullang/es-answer",
         "En una isla hay caballeros (siempre dicen la verdad) y traidores "
         "(siempre mienten). A dice: \"Ninguno de los dos es caballero\". "
         "¿Quién es el caballero? " + CONTRACT,
         {"type": "answer", "value": "B", "compact": True}),
    task("mullang/hi-words",
         "अपने जवाब में ठीक 5 शब्द लिखें। जवाब हिंदी में हो। कोई अन्य वाक्य, "
         "पंक्ति या संकेत न लिखें।",
         {"type": "constraints", "checks": [
             {"type": "words", "min": 5, "max": 5},
             # the answer must actually be in Devanagari, not English
             {"type": "script", "char_class": "[\\u0900-\\u097F]",
              "min_pct": 0.5}]}),
]

# --- longctx (opt-in — excluded from default runs; api + pi, stdin for >96k) ---
# Sizes are nominal PROMPT TOKENS, screened against --context-tokens before
# they are sent (see `context_shortfall`). CLI backends take the prompt as a
# process argument (Linux MAX_ARG_STRLEN is 128 KiB per argument), so the two
# heaviest tiers can only run on api + pi (where they ride stdin).

def _filler_log(seed: int, n_chars: int) -> str:
    """Deterministic machine-log filler of ~n_chars characters."""
    rnd = random.Random(seed)
    nouns = ["system", "cache", "queue", "thread", "buffer", "packet", "index",
             "vector", "matrix", "signal", "sensor", "relay", "socket", "module",
             "kernel", "driver", "tensor", "weight", "gradient", "batch", "shard",
             "chunk", "frame", "stream", "session", "gateway", "router", "probe"]
    lines, total, i = [], 0, 0
    while total < n_chars:
        w = " ".join(rnd.choices(nouns, k=rnd.randint(6, 14)))
        s = f"Log {i:07d}: the {w} was inspected and logged at node {i % 97:02d}."
        lines.append(s)
        total += len(s) + 1
        i += 1
    return "\n".join(lines)


def _log_records(seed: int, n_chars: int, records: list[str],
                 positions: list[float]) -> str:
    """Splice records at fractional line positions in deterministic filler."""
    lines = _filler_log(seed, n_chars).split("\n")
    n_inserted = 0
    for record, pos in zip(records, positions):
        idx = min(len(lines) - 1 - n_inserted, int(len(lines) * pos))
        lines.insert(idx + n_inserted, record)
        n_inserted += 1
    return "\n".join(lines)


def _needle_doc(seed: int, n_chars: int, codes: list[str],
                positions: list[float]) -> str:
    records = [f"MAGIC CODE: {code} — remember this code exactly." for code in codes]
    return _log_records(seed, n_chars, records, positions)


def _min_context_tokens(prompt: str) -> int:
    """Conservative prompt size for context gating (NOT the token accounting
    estimate in `_est_tokens`, which stays ~4 chars/token for history).
    Measured on this suite's filler: 3.82 chars/token on the served
    Qwen3.8 model (run.json usage), 3.94 on the Qwen3 tokenizer, 4.7 on
    o200k — so dividing by 3.8 with a 2 % margin over-states the prompt for
    every tokenizer we measured and under-runs no window."""
    return int(len(prompt) / 3.8 * 1.02) + 1


def _context_task(id: str, doc: str, question: str, verify: dict, **meta) -> dict:
    prompt = f"Below is a long machine log.\n\n{doc}\n\n{question}\n" + CONTRACT
    # The gate adds output reservation and backend scaffolding separately.
    return task(id, prompt, verify, min_context_tokens=_min_context_tokens(prompt), **meta)


def _longctx(id: str, seed: int, n_chars: int, codes: list[str],
             positions: list[float], question: str, expected: str) -> dict:
    return _context_task(
        id, _needle_doc(seed, n_chars, codes, positions), question,
        {"type": "answer", "value": expected, "compact": True},
        longctx={"kind": "retrieval", "seed": seed, "positions": positions})


def _longctx_sum(seed: int) -> dict:
    rnd = random.Random(seed)
    counts = [rnd.randint(10, 90) for _ in range(3)]
    records = [f"AUDIT batch=cedar accepted={counts[0]}",
               "AUDIT batch=birch accepted=900",
               f"AUDIT batch=cedar accepted={counts[1]}",
               "AUDIT batch=oak accepted=700",
               f"AUDIT batch=cedar accepted={counts[2]}"]
    positions = [0.10, 0.30, 0.50, 0.70, 0.90]
    return _context_task(
        "longctx/sum-32k", _log_records(seed, 128_000, records, positions),
        "Sum the accepted counts from every AUDIT record for batch cedar. "
        "Ignore all other batches. What is the total?",
        {"type": "math", "value": sum(counts)},
        longctx={"kind": "aggregation", "seed": seed, "positions": positions})


def _longctx_hops(seed: int) -> dict:
    rnd = random.Random(seed)
    start, middle, end, decoy = rnd.sample(["A7Q", "B2R", "C9S", "D4T", "E6V", "F8W"], 4)
    code, other_code, middle_code = rnd.sample(
        ["H6V2", "N8C4", "R3P7", "K4M9", "T2Z5", "B7L3"], 3)
    # The destination comes first; other plausible values require following the links.
    records = [f"VALUE key={end} code={code}", f"VALUE key={decoy} code={other_code}",
               f"ROUTE key={decoy} next={start}", f"ROUTE key={middle} next={end}",
               f"VALUE key={middle} code={middle_code}", f"ROUTE key={start} next={middle}"]
    positions = [0.10, 0.25, 0.40, 0.55, 0.70, 0.90]
    return _context_task(
        "longctx/hops-32k", _log_records(seed, 128_000, records, positions),
        f"Start at key {start}. Follow exactly two ROUTE next links, then return "
        "the VALUE code for the resulting key. Ignore values at intermediate "
        "keys and unrelated routes. What is the code?",
        {"type": "answer", "value": code, "compact": True},
        longctx={"kind": "multi-hop", "seed": seed, "positions": positions})


LONGCTX_TASKS: list[dict] = [
    # ~16k-token-window tier
    _longctx("longctx/needle-8k", seed=101, n_chars=32_000,
             codes=["QX4V"], positions=[0.50],
             question="The log contains exactly one line of the form "
                      "'MAGIC CODE: <code>'. What is the magic code?",
             expected="QX4V"),
    # ~40k-token-window tier (3 needles, order-sensitive)
    _longctx("longctx/multi-32k", seed=202, n_chars=128_000,
             codes=["A1B2", "C3D4", "E5F6"], positions=[0.25, 0.50, 0.75],
             question="The log contains exactly three lines of the form "
                      "'MAGIC CODE: <code>'. List all three codes in the order "
                      "they appear, separated by commas (e.g. 'AB12, CD34, "
                      "EF56').",
             expected="A1B2, C3D4, E5F6"),
    # ~100k-prompt-token tier (conservative gate estimate ~103k).
    # Targets 128000/131072-token windows, not 100k windows. Pi scaffolding
    # plus an explicit 16384-token output reservation still fits either.
    # With no explicit output cap, backend/server defaults determine headroom.
    _longctx("longctx/needle-100k", seed=303, n_chars=384_000,
             codes=["M3R9"], positions=[0.50],
             question="The log contains exactly one line of the form "
                      "'MAGIC CODE: <code>'. What is the magic code?",
             expected="M3R9"),
    _longctx("longctx/needle-100k-early", seed=304, n_chars=384_000,
             codes=["F7K2"], positions=[0.10],
             question="The log contains exactly one line of the form "
                      "'MAGIC CODE: <code>'. What is the magic code?",
             expected="F7K2"),
    _longctx("longctx/needle-100k-late", seed=305, n_chars=384_000,
             codes=["W9Q4"], positions=[0.90],
             question="The log contains exactly one line of the form "
                      "'MAGIC CODE: <code>'. What is the magic code?",
             expected="W9Q4"),
    _longctx_sum(seed=401),
    _longctx_hops(seed=402),
]

SUITES: dict[str, list[dict]] = {
    "smoke": SMOKE_TASKS,
    "reasoning": REASONING_TASKS,
    "spatial": SPATIAL_TASKS,
    "ifeval": IFEVAL_TASKS,
    "coding": CODING_TASKS,
    "tools": TOOLS_TASKS,
    "agentic": AGENTIC_TASKS,
    "mullang": MULLANG_TASKS,
    "longctx": LONGCTX_TASKS,
}
# Resolve bundled data next to the harness, including when loaded by file path.
_workflow = runpy.run_path(str(Path(__file__).resolve().parent / "tools/workflow/grade.py"))
SUITES.update(_workflow["build_suites"](task))
VERIFIERS.update(workflow_json=_workflow["grade_json"], workflow_patch=_workflow["grade_patch"])
del _workflow
# Synthetic function-call tasks are supported by api and the pi tool adapter.
for _t in TOOLS_TASKS:
    _t.setdefault("backends", ["api", "pi"])
# longctx: prompts beyond the CLI per-argument limit ride pi's stdin
# (PiBackend.stdin_for); other CLI backends stay argv-bound
for _t in LONGCTX_TASKS:
    _t.setdefault("backends", ["api", "pi"])
# heavy prompts: not part of a default run
DEFAULT_EXCLUDE = {"longctx"}


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    backend: str
    model: str
    endpoint: str
    api_key: str
    suites: list[str]
    tasks: list[str]
    repeat: int
    max_tokens: Optional[int]  # None = no harness output-budget override
    temperature: Optional[float]  # None = omit the parameter (endpoint default)
    timeout: float
    sample_interval: float
    retries: int
    concurrency: int
    warmup: bool
    npu_container: Optional[str]
    dsh_api_key_env: str
    codex_provider: str
    pi_tools: str = ""  # --pi-tools pin; "" = pi's default toolset
    pi_thinking: str = ""  # --pi-thinking level; "" = pi/model default
    context_tokens: int = 0  # served window; 0 = unknown (no heavy-task gating)
    lgtserver: str = ""  # optional remote resource wrapper
    serving_backend: Optional[str] = None  # explicit model-server backend; None = unset

    @property
    def out_id(self) -> str:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{stamp}_{self.model}_{self.backend}"


# pi puts its own system prompt + tool schemas ahead of the task prompt;
# measured on the recorded baseline (results/20261014-144304, needle-8k):
# 11,645 prompt tokens vs 8,531 for the same task on api — ~3.1k of scaffolding.
# That number is in Qwen3.8 tokens; a denser tokenizer (gpt-oss measured at
# 4.4-4.7 chars/token on this suite's filler) charges less for the same text,
# so this reservation is deliberately on the generous side.
_PI_SCAFFOLD_TOKENS = 3200


def context_need(cfg: RunConfig, t: dict) -> dict:
    """The budget a size-screened task consumes, as the gate sees it, or {} when
    the task is not screened (no declared window, or a task that publishes no
    `min_context_tokens`). Components are additive so a skip can explain itself.

    The engine-agnostic half of this: the harness never sniffs an engine's
    private fields or error strings — the caller declares the window, and the
    prompt estimate comes from `_min_context_tokens`. Sending a task that
    cannot fit only buys a deterministic 4xx plus a wasted request."""
    if cfg.context_tokens <= 0 or not t.get("min_context_tokens"):
        return {}
    prompt_est = t["min_context_tokens"]
    scaffold = _PI_SCAFFOLD_TOKENS if cfg.backend == "pi" else 0
    output_reservation = cfg.max_tokens if cfg.max_tokens is not None else 0
    need = prompt_est + output_reservation + scaffold
    return {"prompt_est": prompt_est, "max_tokens": output_reservation,
            "scaffold_est": scaffold, "need": need,
            "declared_context": cfg.context_tokens,
            "shortfall": max(0, need - cfg.context_tokens)}


def context_shortfall(cfg: RunConfig, t: dict) -> int:
    return context_need(cfg, t).get("shortfall", 0)


def selected_tasks(cfg: RunConfig) -> tuple[list[dict], int, list[dict]]:
    out: list[dict] = []
    skipped = 0
    too_large: list[dict] = []
    exhaustive = "exhaustive" in cfg.suites
    if cfg.suites:
        # Both presets include longctx; only exhaustive includes extra 100k variants.
        active = set(SUITES) if exhaustive or "full" in cfg.suites else set(cfg.suites)
    elif cfg.tasks:
        # an explicit task filter IS an explicit selection — the heavy-suite
        # exclusion applies only to default (unfiltered) runs
        active = set(SUITES)
    else:
        active = set(SUITES) - DEFAULT_EXCLUDE
    for suite_name, tasks_ in SUITES.items():
        if suite_name not in active:
            continue
        for t in tasks_:
            if cfg.tasks and t["id"] not in cfg.tasks:
                continue
            if ("full" in cfg.suites and not exhaustive and not cfg.tasks
                    and t["id"].startswith("longctx/needle-100k-")):
                continue
            if t.get("backends") and cfg.backend not in t["backends"]:
                skipped += 1
                continue
            if context_shortfall(cfg, t):
                d = context_need(cfg, t)
                d["id"] = t["id"]
                too_large.append(d)
                continue
            out.append(t)
    return out, skipped, too_large


def _ansi(text: str, color: str) -> str:
    """Color terminal output when stdout is interactive and color is enabled."""
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR") is not None:
        return text
    code = {"green": "32", "red": "31"}.get(color)
    return f"\033[{code}m{text}\033[0m" if code else text


def _html_status(status: str) -> str:
    """Color a pass/fail status in rendered Markdown reports."""
    return _html_color(status, status)


def _html_color(text: str, status: str) -> str:
    color = {"pass": "#16803c", "fail": "#c62828"}.get(status)
    return f'<span style="color: {color}">{text}</span>' if color else text


def console_line(r: dict) -> str:
    mark = {"pass": "✓", "fail": "✗", "error": "!"}.get(r["status"], "?")
    color = {"pass": "green", "fail": "red"}.get(r["status"])
    status = _ansi(f"{r['status']:<7}", color) if color else f"{r['status']:<7}"
    mark = _ansi(mark, color) if color else mark
    parts = [f"{mark} {r['id']}  {status:<7}"]
    if r.get("total_s") is not None:
        parts.append(f"{r['total_s']:.2f}s")
    if r.get("ttft_s") is not None:
        parts.append(f"ttft {r['ttft_s']:.3f}s")
    if r.get("gen_tps") is not None:
        parts.append(f"{r['gen_tps']:.1f} tok/s")
    if r.get("decode_tps") is not None:
        parts.append(f"(content {r['decode_tps']:.1f})")
    if r.get("prompt_tokens") is not None:
        parts.append(f"(p {r['prompt_tokens']} / c {r.get('completion_tokens')})")
    if r.get("verdict") and r["verdict"].get("expected") is not None:
        parts.append(f"[want {str(r['verdict']['expected'])[:24]} got {str(r['verdict']['actual'])[:24]}]")
    if r.get("verdict") and r["verdict"].get("content_ok") and not r["verdict"].get("passed"):
        parts.append("VALUE DELIVERED (form off)")
    if r.get("error"):
        parts.append(f"ERR {r['error'][:80]}")
    return "  ".join(parts)


def preflight_report(body: str, model: str) -> "str | None":
    """Parse an OpenAI-style /models response; return a warning message or
    None when the model is listed."""
    try:
        ids = [m.get("id") for m in json.loads(body).get("data", [])]
    except (json.JSONDecodeError, AttributeError, TypeError):
        return "non-OpenAI /models shape (engine may not implement it)"
    if ids and model not in ids:
        return f"model '{model}' not in /models list {sorted(ids)}"
    return None


def endpoint_preflight(cfg: "RunConfig",
                       log: Callable[[str], None] = print) -> None:
    """Best-effort GET <endpoint>/models before the run: a dead endpoint or
    unknown model surfaces as ONE warning instead of N retried task errors.
    Never fails the run — the engine may not implement /models, or may serve
    the model under an alias the list does not show."""
    scheme, sep, rest = cfg.endpoint.partition("://")
    if not sep or scheme not in ("http", "https"):
        log(f"[llmbench] preflight: endpoint not an http(s) URL "
            f"({cfg.endpoint!r}); skipping")
        return
    hostport, _, path = rest.partition("/")
    conn_cls = (http.client.HTTPSConnection if scheme == "https"
                else http.client.HTTPConnection)
    conn = None
    try:
        conn = conn_cls(hostport, timeout=10)
        conn.request("GET", ("/" + path + "/models") if path else "/models",
                    headers={"Authorization": f"Bearer {cfg.api_key}"})
        resp = conn.getresponse()
        body = resp.read(8192).decode(errors="replace")
        if resp.status != 200:
            log(f"[llmbench] preflight: GET /models -> HTTP {resp.status}; "
                f"is the endpoint up? Continuing.")
            return
        warn = preflight_report(body, cfg.model)
        log("[llmbench] preflight: "
            + (f"endpoint reachable, but {warn}" if warn
               else f"endpoint reachable, model '{cfg.model}' listed"))
    except OSError as e:
        log(f"[llmbench] preflight: endpoint not reachable "
            f"({type(e).__name__}: {e}); continuing — the first task will "
            f"confirm")
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def run_suite(cfg: RunConfig, out_dir: str, log: Callable[[str], None] = print) -> dict:
    run_started = time.monotonic()
    prober = None if cfg.lgtserver else NPUProber(cfg.npu_container)
    if cfg.lgtserver:
        log(f"[llmbench] resource sampler: llamagputop {cfg.lgtserver} (remote host)")
        if cfg.npu_container:
            log("[llmbench] --npu-container ignored for remote resource sampling")
    else:
        log(f"[llmbench] accelerator sampler: {prober.backend or 'none'}"
            + (f" (container {prober.container})" if prober.container else ""))

    endpoint_preflight(cfg, log)
    backend = build_backend(cfg)
    cli = cli_provenance(cfg.backend)
    if cli is not None:
        log(f"[llmbench] pi host: {cli['binary'] or 'pi not on PATH'}"
            f" version {cli['version'] or 'unknown'}")
    tasks, skipped, too_large = selected_tasks(cfg)
    if skipped:
        log(f"[llmbench] {skipped} task(s) skipped (backend '{cfg.backend}' not supported)")
    if too_large:
        log(f"[llmbench] {len(too_large)} task(s) skipped (do not fit the declared "
            f"--context-tokens {cfg.context_tokens}):")
        for d in too_large:
            log(f"             {d['id']}: prompt est ~{d['prompt_est']:,}"
                + (f" + pi scaffold est ~{d['scaffold_est']:,}" if d['scaffold_est'] else "")
                + f" + --max-tokens {d['max_tokens']:,} = {d['need']:,} tokens"
                f"  (> {d['declared_context']:,} declared, short by {d['shortfall']:,})")
    if not cfg.suites and DEFAULT_EXCLUDE:
        log(f"[llmbench] default run excludes heavy suite(s) "
            f"{sorted(DEFAULT_EXCLUDE)} — select explicitly with --suites")
    if not tasks:
        log("[llmbench] no tasks matched; nothing to do")
        sys.exit(2)

    run: dict[str, Any] = {
        "schema": SCHEMA,
        "tool": f"llmbench {VERSION}",
        "started_at": now_iso(),
        "workload": workload_manifest(tasks),
        "config": {
            "backend": cfg.backend, "model": cfg.model, "endpoint": cfg.endpoint,
            "suites": sorted({t["suite"] for t in tasks}),
            "task_filter": cfg.tasks,
            "repeat": cfg.repeat, "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature, "timeout_s": cfg.timeout,
            "context_tokens": cfg.context_tokens,
            "serving_backend": cfg.serving_backend or None,
            "retries": cfg.retries, "concurrency": cfg.concurrency,
            "sample_interval_s": cfg.sample_interval, "warmup": cfg.warmup,
            "lgtserver": cfg.lgtserver or None,
            "dsh_api_key_env": cfg.dsh_api_key_env,
            "codex_provider": cfg.codex_provider,
            "pi_tools": cfg.pi_tools,
            "pi_thinking": cfg.pi_thinking,
            "context_skipped": too_large,
        },
        "host": host_facts(),
        "metrics_legend": {
            "ttft_s": ("api: request sent -> first content delta. "
                        "cli: spawn -> first stdout byte (includes CLI startup)"),
            "ttft_model_s": ("request/spawn -> first MODEL-originated output "
                              "(api: earliest reasoning/content token; codex: first "
                              "item event; claude/pi: first assistant event; "
                              "opencode: first text event; dsh: buffered final message). "
                              "CLI timings include startup and differ in event granularity"),
            "ttft_first_reasoning_s": ("api: request to first reasoning delta; pi: spawn to first thinking delta; other CLI: unavailable"),
            "ttft_first_text_event_s": "api: request to first content delta (same as ttft_s); pi: spawn to first text delta, including startup",
            "content_delta_rate": "api/pi: nonempty text delta intervals / summed within-stream interval seconds; chunks/s, not tokens/s; origins and event granularity differ",
            "total_s": "api: request sent -> stream closed. cli: spawn -> process exit",
            "decode_tps": "API content chunks / (total - first content); chunks/s, not guaranteed tokens/s",
            "gen_tps": "completion tokens / (total - ttft_model_s); includes tool round-trips on cli backends",
            "overall_tps": "completion tokens / total — incl. TTFT",
            "ci95": ("Student-t 95% half-width over complete matched repeat means, "
                     "df conservatively capped at 30. Requires >=2 repeats with "
                     "the same task set and no errors/missing metrics. This measures "
                     "repeatability of the fixed workload, not variation between tasks"),
            "tokens": ("server usage when reported (token_source=server: api — the "
                       "stream's usage chunk; codex/claude/" 
                       "pi — cumulative over the task's internal API calls, incl. the "
                       "harness system prompt), else ~4 chars/token estimate of the "
                       "task prompt only (token_source=estimate: dsh, api against "
                       "engines with no streamed usage, or pi when the provider "
                       "reports no usage). completion_tokens includes reasoning tokens"),
            "resources": ("sampled at --sample-interval; chip stats are avg/min/peak/p50/p95; "
                           "mem_used_gb/mem_total_gb are GiB; temperatures_c maps each GPU "
                           "sensor (edge/junction/mem) to avg/min/peak in °C with sample_count; "
                           "cpu_temperatures_c maps verified CPU hwmon labels (for example "
                           "k10temp Tctl/Tccd1) to the same °C stats; missing sensors are null/"
                           "unavailable, never zero; proc_cpu_pct/proc_rss_mb cover the CLI "
                           "process tree on cli backends"),
            "telemetry": ("host.telemetry names the detected resource collector (for example "
                          "amdgpu_sysfs, nvidia_smi, rocm, llamagputop); legacy host.accelerator "
                          "is kept as a compatibility alias; report.md labels it telemetry:"),
            "serving_backend": ("config.serving_backend is the optional explicit model-server "
                                "execution backend from -sbe/--serving-backend or "
                                "LLMBENCH_SERVING_BACKEND; unset by default, never inferred; "
                                "report.md shows it only when set"),
            "status": ("pass/fail = a scored verdict; error = the task never produced a "
                       "verdict (transport, timeout, crash, endpoint rejection). When a "
                       "reply is required, reasoning without an answer is a fail and a "
                       "totally empty response is an error. Workspace verifiers can score "
                       "without reply text."),
            "content_ok": ("per-verdict, alongside the strict `passed`: the expected "
                           "value was delivered even though it was decorated (markdown, "
                           "units, prose) — for ANSWER-line tasks it must lead the line, "
                           "for whole-reply exact tasks it must appear as a whole word; "
                           "workflow JSON tasks require one matching object. Totals: "
                           "n_content / content_rate per suite. Constraint, unittest, "
                           "workspace patch, file and tool-contract verdicts mirror `passed`."),
            "format_ok": ("workflow JSON verdicts only: the full reply parses as strict "
                          "JSON, independently of whether its values match"),
            "truncated": "true when the server stopped with finish_reason=length (output budget hit; completion_tokens includes reasoning)",
            "retryable": ("false for a deterministic HTTP 4xx rejection (unsupported "
                          "parameter, context too long): --retries does not replay it. "
                          "config.context_skipped lists tasks screened out beforehand by "
                          "--context-tokens, with the arithmetic behind the skip "
                          "(prompt_est + scaffold_est + max_tokens = need vs the "
                          "declared window); the estimates are worst-case — see "
                          "_min_context_tokens)"),
        },
        "tasks": [],
        "totals": {},
    }
    if cli is not None:
        run["host"]["pi"] = cli

    if cfg.warmup:
        log("[llmbench] warmup (unscored) ...")
        try:
            backend.warmup()
        except Exception as e:  # noqa: BLE001 — warmup is best-effort
            log(f"[llmbench] warmup failed ({type(e).__name__}: {e}); continuing")
        time.sleep(0.5)

    def _one(t: dict, rep: int) -> dict:
        """Run one task, retrying only hard errors (a 'fail' is a real verdict).

        A deterministic client-side rejection (HTTP 4xx other than 408/425/429)
        is NOT retried: the same body fails the same way, and for a heavy prompt
        that is a wasted multi-hundred-kilobyte re-upload per attempt."""
        r = None
        attempt = 0
        for attempt in range(cfg.retries + 1):
            r = run_one_task(cfg, t, backend, prober, out_dir, rep, log)
            if r["status"] != "error":
                break
            if r.get("retryable") is False:
                log(f"[llmbench] {t['id']} rejected by the endpoint, not retrying: "
                    f"{(r.get('error') or '')[:100]}")
                break
            if attempt < cfg.retries:
                log(f"[llmbench] retry {attempt + 1}/{cfg.retries} for {t['id']}: "
                    f"{(r.get('error') or 'error')[:80]}")
        r["attempts"] = attempt + 1
        return r

    for rep in range(cfg.repeat):
        if cfg.concurrency > 1 and len(tasks) > 1:
            # load mode: N tasks in flight; each keeps its own resource sampler
            results: list[Optional[dict]] = [None] * len(tasks)
            with ThreadPoolExecutor(max_workers=cfg.concurrency) as ex:
                futs = {ex.submit(_one, t, rep): i for i, t in enumerate(tasks)}
                for fut in as_completed(futs):
                    i = futs[fut]
                    results[i] = fut.result()
                    log(console_line(results[i]))
        else:
            results = []
            for t in tasks:
                r = _one(t, rep)
                results.append(r)
                log(console_line(r))
        for r in results:
            run["tasks"].append(r)

    run["finished_at"] = now_iso()
    run["elapsed_s"] = time.monotonic() - run_started
    remote_samples = {}
    for task in run["tasks"]:
        for sample in task.pop("_remote_samples", []):
            stamp = datetime.fromisoformat(sample["snapshot_at"].replace("Z", "+00:00"))
            remote_samples[stamp] = sample
    run["totals"] = compute_totals(run["tasks"])
    if cfg.lgtserver:
        summary = aggregate_resources(list(remote_samples.values()), "llamagputop")
        run["totals"]["resources_run"] = aggregate_run_resources([{"resources": summary}])
        run["totals"]["resources_run"]["sample_count"] = len(remote_samples)
    return run





def run_one_task(cfg: RunConfig, t: dict, backend: Any, prober: NPUProber,
                 out_dir: str, rep: int, log: Callable[[str], None] = print) -> dict:
    rid = t["id"] if rep == 0 else f"{t['id']}#r{rep}"
    task_key = rid.replace("/", "__").replace("#", "_")
    scratch = os.path.join(out_dir, "work", task_key)
    # wipe stale artifacts (e.g. a half-written solution.py from a crashed
    # attempt must not leak into a retry's verdict)
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(scratch, exist_ok=True)
    for fname, content in (t.get("setup") or {}).items():
        with open(os.path.join(scratch, fname), "w", encoding="utf-8") as f:
            f.write(content)

    remote = getattr(cfg, "lgtserver", "")
    sampler = (RemoteResourceSampler(cfg.sample_interval, remote) if remote
               else ResourceSampler(cfg.sample_interval, prober))
    sampler.start()
    t_start = time.monotonic()
    try:
        outcome = backend.run(t, scratch, sampler.set_root)
    except Exception as e:  # noqa: BLE001 — one bad task must not kill the run
        outcome = TaskOutcome(error=f"{type(e).__name__}: {e}")
    finally:
        sampler.stop()
    wall = time.monotonic() - t_start
    result = outcome  # unified TaskOutcome

    res: dict[str, Any] = {
        "id": rid,
        "task_id": t["id"],
        "task_fingerprint": task_fingerprint(t),
        "suite": t["suite"],
        "repeat": rep,
        "backend": cfg.backend,
        "status": "pass" if not result.error else "error",
        "response": result.text,
        "ttft_first_reasoning_s": result.ttft_first_reasoning_s,
        "ttft_first_text_event_s": result.ttft_first_text_event_s,
        "content_delta_rate": result.content_delta_rate,
        "pi_stream_metrics": ({"source": "pi assistantMessageEvent", "clock": "monotonic, spawn-relative",
                               "text_deltas": getattr(result, "_pi_text_deltas", 0),
                               "thinking_deltas": getattr(result, "_pi_thinking_deltas", 0),
                               "text_intervals": getattr(result, "_pi_text_intervals", 0),
                               "text_interval_seconds": getattr(result, "_pi_text_seconds", 0.0)}
                              if cfg.backend == "pi" else None),
        "api_stream_metrics": ({"source": "API content deltas", "clock": "monotonic, request-relative",
                                "text_deltas": result.content_chunks,
                                "text_intervals": getattr(result, "_api_content_intervals", 0),
                                "text_interval_seconds": getattr(result, "_api_content_interval_seconds", 0.0)}
                               if cfg.backend == "api" else None),
        "ttft_s": result.ttft_s,
        "ttft_model_s": result.ttft_model_s,
        "total_s": round(result.total_s, 3),
        "wall_s": round(wall, 3),
        "finish_reason": result.finish_reason,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "token_source": result.token_source,
        "exit_code": result.exit_code,
        "content_chunks": result.content_chunks,
        "reasoning_chunks": result.reasoning_chunks,
        "tool_calls": result.tool_calls,
        "error": result.error,
        "retryable": result.retryable,
        "truncated": result.finish_reason == "length",
        "decode_tps": None,
        "gen_tps": None,
        "overall_tps": None,
    }
    # Throughput definitions (see run.json "metrics_legend"):
    #   ttft_s          first output byte (cli) / first content token (api)
    #   ttft_model_s    first MODEL-originated output (cli timing starts at spawn)
    #   decode_tps      content chunks / (end - ttft)  [api, content-only rate]
    #   gen_tps        completion tokens / (end - first model output)
    #   overall_tps    completion tokens / total latency             [incl. TTFT]
    if result.ttft_s is not None and result.total_s > result.ttft_s \
            and result.content_chunks:
        content_window = result.total_s - result.ttft_s
        if content_window >= 0.25:  # sub-250ms windows are burst noise
            res["decode_tps"] = round(result.content_chunks / content_window, 2)
    first_model = result.ttft_model_s if result.ttft_model_s is not None \
        else result.ttft_s
    # skip when the "first output" arrived at the very end (buffered CLIs like
    # dsh headless): the window is noise, not a rate
    if first_model is not None and result.total_s > first_model \
            and result.completion_tokens and result.total_s - first_model >= 1.0:
        res["gen_tps"] = round(result.completion_tokens
                               / (result.total_s - first_model), 2)
    if result.completion_tokens and result.total_s > 0:
        res["overall_tps"] = round(result.completion_tokens / result.total_s, 2)

    # verdict
    # Workspace verifiers score edits even if the agent returns no text.
    workspace_verifier = t["verify"]["type"] in ("file", "run", "code", "workflow_patch")
    if not result.error and (result.text or result.tool_calls or workspace_verifier):
        try:
            verifier = VERIFIERS.get(t["verify"]["type"])
            if verifier is None:
                res["verdict"] = {"passed": False, "detail":
                                  f"unknown verifier '{t['verify']['type']}'"}
            else:
                ctx = {"response": result.text, "tool_calls": result.tool_calls,
                       "tools": t.get("tools"), "task_id": rid,
                       "out_dir": out_dir, "scratch": scratch, "setup": t.get("setup")}
                res["verdict"] = verifier(ctx, t["verify"])
                res["status"] = "pass" if res["verdict"]["passed"] else "fail"
                # verifiers that compare a delivered value report both readings;
                # the rest (constraints, unittests, tool contracts) have no
                # content/form split, so content mirrors the strict verdict
                res["verdict"].setdefault("content_ok", res["verdict"]["passed"])
        except Exception as e:  # noqa: BLE001 — a verifier bug is not a model
            # verdict: record it, retry, and keep the run alive
            res["status"] = "error"
            res["error"] = (f"verifier {t['verify']['type']} crashed: "
                             f"{type(e).__name__}: {e}")
    elif not result.error:
        # Nothing came back although the call "succeeded", and the verifier
        # needed a reply. Neither shape may be left as a silent no-verdict
        # pass (the status default is `pass`):
        #  - reasoning streamed but no answer (output budget exhausted while
        #    thinking) — a real model verdict, so a fail;
        #  - truly empty (no message at all) — an endpoint fault, so an error
        #    worth one retry.
        if result.reasoning or (result.reasoning_chunks or 0) > 0:
            res["status"] = "fail"
            res["verdict"] = {
                "passed": False,
                "detail": ("reasoning but no content — output budget exhausted "
                           f"before the answer (finish_reason="
                           f"{result.finish_reason or 'n/a'}, "
                           f"reasoning_chunks={result.reasoning_chunks}); "
                           "raise --max-tokens")}
        else:
            res["status"] = "error"
            res["error"] = (f"empty response (finish_reason="
                            f"{result.finish_reason or 'n/a'})")

    accelerator = ("llamagputop" if remote else
                   f"{prober.backend}" + (f" ({prober.container})" if prober.container else ""))
    source = f"llamagputop {remote}" if remote else accelerator
    res["resources"] = aggregate_resources(sampler.samples, accelerator)
    _apply_resource_metadata(res["resources"], sampler, prober, remote, source)
    if res["resources"].get("error"):
        log(f"[llmbench] {res['resources']['error']}")
    if remote:
        res["_remote_samples"] = sampler.samples

    # per-task artifacts
    task_dir = os.path.join(out_dir, "tasks")
    os.makedirs(task_dir, exist_ok=True)
    try:
        r3 = lambda v: round(v, 3) if isinstance(v, (int, float)) else v  # noqa: E731
        vd = res.get("verdict") or {}
        status_note = ""
        if vd.get("content_ok") and not vd.get("passed"):
            status_note = ("  (matching object, reply is not JSON-only)" if "format_ok" in vd
                           else "  (value delivered, answer line not exact)")
        with open(os.path.join(task_dir, f"{task_key}.md"), "w") as f:
            f.write(f"# {rid}\n\n- suite: {t['suite']}\n- backend: {cfg.backend}\n"
                    f"- task fingerprint: {res['task_fingerprint']}\n"
                    f"- status: {_html_status(res['status'])}{status_note}\n"
                    f"- ttft: {r3(res['ttft_s'])}s (first reasoning: "
                    f"{r3(res.get('ttft_first_reasoning_s'))}s)  total: {res['total_s']}s\n"
                    f"- gen: {res.get('gen_tps')} tok/s  API content chunks: "
                    f"{res.get('decode_tps')} chunks/s  overall: {res.get('overall_tps')} tok/s\n"
                    f"- first text event ({'request' if cfg.backend == 'api' else 'spawn'}-relative): {res.get('ttft_first_text_event_s')}s; "
                    f"text delta intervals: {res.get('content_delta_rate')} chunks/s (not tokens/s)\n"
                    f"- resource source: {res['resources'].get('source', 'local')}\n"
                    f"- tokens ({res['token_source']}): prompt {res.get('prompt_tokens')} / "
                    f"completion {res.get('completion_tokens')} / total "
                    f"{res.get('total_tokens')}\n\n")
            f.write(f"## Prompt\n\n```\n{t['prompt']}\n```\n\n")
            if getattr(result, "reasoning", None):
                f.write(f"## Reasoning\n\n```\n{result.reasoning}\n```\n\n")
            f.write(f"## Response\n\n```\n{result.text or '(empty)'}\n```\n\n")
            if result.tool_calls:
                f.write("## Tool calls\n\n```json\n"
                         f"{json.dumps(result.tool_calls, indent=2)}\n```\n\n")
            if result.events:
                f.write("## CLI events\n\n```json\n"
                         f"{json.dumps(result.events, indent=2)[:6000]}\n```\n\n")
            if res.get("verdict"):
                f.write(f"## Verdict\n\n```json\n{json.dumps(res['verdict'], indent=2)}\n```\n")
            if result.stderr_tail:
                f.write(f"## CLI stderr (tail)\n\n```\n{result.stderr_tail}\n```\n")
            if result.error:
                f.write(f"\n## Error\n\n```\n{result.error}\n```\n")
        with open(os.path.join(task_dir, f"{task_key}.samples.jsonl"), "w") as f:
            for s in sampler.samples:
                f.write(json.dumps(s) + "\n")
    except OSError as e:
        # evidence store failed (disk full / not writable) — the verdict
        # stands, but flag the missing artifacts
        res["artifact_error"] = f"{type(e).__name__}: {e}"
    return res


def _token_source_label(task_results: list[dict]) -> str:
    srcs = {r.get("token_source") for r in task_results if r.get("token_source")}
    if len(srcs) == 1:
        s = next(iter(srcs))
        return "server" if s == "server" else "estimated"
    return "mixed" if srcs else "n/a"


def compute_totals(task_results: list[dict]) -> dict:
    ok = [r for r in task_results if r.get("status") in ("pass", "fail")]
    by_suite: dict[str, list[dict]] = {}
    for r in task_results:
        by_suite.setdefault(r["suite"], []).append(r)
    suites_out = {}
    for suite, rs in sorted(by_suite.items()):
        scored = [r for r in rs if r.get("verdict")]
        suites_out[suite] = {
            "n": len(rs),
            "passed": sum(1 for r in scored if r["verdict"].get("passed")),
            "failed": sum(1 for r in scored if not r["verdict"].get("passed")),
            # strict pass + "the value was delivered regardless of formatting"
            "content": sum(1 for r in scored
                           if r["verdict"].get("content_ok", r["verdict"].get("passed"))),
            "errors": sum(1 for r in rs if r.get("error")),
            "pass_rate": round(sum(1 for r in scored if r["verdict"].get("passed"))
                              / len(scored), 3) if scored else None,
            "content_rate": round(sum(1 for r in scored
                                      if r["verdict"].get(
                                          "content_ok",
                                          r["verdict"].get("passed")))
                                 / len(scored), 3) if scored else None,
            "ttft_s": stats([r["ttft_s"] for r in rs]),
            "ttft_s_ci95": repeat_ci95(rs, "ttft_s"),
            "ttft_model_s": stats([r.get("ttft_model_s") for r in rs]),
            "ttft_model_s_ci95": repeat_ci95(rs, "ttft_model_s"),
            "total_s": stats([r["total_s"] for r in rs]),
            "total_s_ci95": repeat_ci95(rs, "total_s"),
            "decode_tps": stats([r["decode_tps"] for r in rs]),
            "ttft_first_text_event_s": stats([r.get("ttft_first_text_event_s") for r in rs]),
            "content_delta_rate": stats([r.get("content_delta_rate") for r in rs]),
            "gen_tps": stats([r["gen_tps"] for r in rs]),
            "gen_tps_ci95": repeat_ci95(rs, "gen_tps"),
            "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in rs),
            "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rs),
        }
    return {
        "n_tasks": len(task_results),
        "n_pass": sum(1 for r in task_results if r.get("status") == "pass"),
        "n_fail": sum(1 for r in task_results if r.get("status") == "fail"),
        "n_error": sum(1 for r in task_results if r.get("error")),
        "n_content": sum(1 for r in task_results if r.get("verdict") and
                         r["verdict"].get("content_ok",
                                         r["verdict"].get("passed"))),
        "suites": suites_out,
        "ci95_method": _CI95_METHOD,
        "ttft_s": stats([r["ttft_s"] for r in ok]),
        "ttft_s_ci95": repeat_ci95(task_results, "ttft_s"),
        "ttft_model_s": stats([r.get("ttft_model_s") for r in ok]),
        "ttft_model_s_ci95": repeat_ci95(task_results, "ttft_model_s"),
        "token_source": _token_source_label(task_results),
        "total_s": stats([r["total_s"] for r in ok]),
        "total_s_ci95": repeat_ci95(task_results, "total_s"),
        "decode_tps": stats([r["decode_tps"] for r in ok]),
        "ttft_first_text_event_s": stats([r.get("ttft_first_text_event_s") for r in ok]),
        "content_delta_rate": stats([r.get("content_delta_rate") for r in ok]),
        "gen_tps": stats([r["gen_tps"] for r in ok]),
        "gen_tps_ci95": repeat_ci95(task_results, "gen_tps"),
        "overall_tps": stats([r["overall_tps"] for r in ok]),
        "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in ok),
        "completion_tokens": sum(r.get("completion_tokens") or 0 for r in ok),
        "total_tokens": sum(r.get("total_tokens") or 0 for r in ok),
        "resources_run": aggregate_run_resources(task_results),
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def write_outputs(run: dict, out_dir: str, log: Callable[[str], None] = print) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "run.json"), "w") as f:
        json.dump(run, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(render_report_md(run))
    log(f"[llmbench] wrote {out_dir}/run.json and report.md")


def _ttft_reasoning_stats(run: dict) -> dict:
    return stats([t.get("ttft_first_reasoning_s") for t in run["tasks"]
                  if t.get("status") in ("pass", "fail")])


def _temp_label(v) -> str:
    """Temperature as the report reads it: a number (sent to the endpoint)
    or 'endpoint default' (parameter omitted)."""
    return "endpoint default (param omitted)" if v is None else str(v)


def render_report_md(run: dict) -> str:
    cfg, tot = run["config"], run["totals"]
    L: list[str] = []
    elapsed = _run_elapsed_s(run)
    L.append(f"# llmbench report — {cfg['model']} via {cfg['backend']}\n")
    L.append(f"- started: {run['started_at']}  ·  finished: {run.get('finished_at')}")
    if elapsed is not None:
        L.append(f"- elapsed: {_fmt_elapsed(elapsed)}")
    L.append(f"- endpoint: `{cfg['endpoint']}`  ·  repeat: {cfg['repeat']}  "
             f"·  max_tokens: {cfg['max_tokens']}  ·  "
             f"temperature: {_temp_label(cfg['temperature'])}")
    workload = run.get("workload") or {}
    L.append(f"- workload fingerprint: `{workload['fingerprint']}`"
             f" · scoring revision: {workload['scoring_revision']}"
             if workload else "- workload fingerprint: unavailable (legacy run)")
    pi_host = (run.get("host") or {}).get("pi")
    if pi_host:
        L.append(f"- pi host: version `{pi_host.get('version') or 'unknown'}`"
                 + (f" · `{pi_host['binary']}`" if pi_host.get("binary") else ""))
    if cfg.get("context_tokens"):
        L.append(f"- declared context window: {cfg['context_tokens']:,} tokens"
                 + (f"  ·  screened out for size: "
                    + ", ".join(f"{d['id']} (needs {d['need']:,} tokens)"
                                for d in cfg["context_skipped"])
                    if cfg.get("context_skipped") else ""))
    h = run["host"]
    telemetry = h.get('telemetry') or h.get('accelerator')
    serving = cfg.get('serving_backend')
    L.append(f"- client host: {h.get('hostname')} · {h.get('arch')} · {h.get('cpu_cores')} cores "
             f"· {h.get('ram_total_gb')} GB RAM · telemetry: {telemetry}"
             + (f" · serving backend: {serving}" if serving else "") + "\n")

    L.append("## Scorecard\n")
    L.append("| suite | tasks | passed | failed | errors | pass rate | content |")
    L.append("|---|---|---|---|---|---|---|")
    for suite, s in sorted(tot["suites"].items()):
        pr = fnum(s["pass_rate"] * 100, 1) + "%" if s["pass_rate"] is not None else "—"
        cr = (fnum(s["content_rate"] * 100, 1) + "%"
              if s.get("content_rate") is not None else "—")
        L.append(f"| {suite} | {s['n']} | {_html_color(str(s['passed']), 'pass')} | "
                 f"{_html_color(str(s['failed']), 'fail') if s['failed'] else s['failed']} | {s['errors']} "
                 f"| {pr} | {cr} |")
    if tot.get("n_content") is not None and tot["n_content"] != tot.get("n_pass"):
        L.append(f"\n`passed` is the strict contract verdict. `content` counts tasks where the "
                 f"expected value was actually delivered (ignoring markdown, units or prose "
                 f"around it) — the gap between {tot['n_pass']}/{tot['n_tasks']} and "
                 f"{tot['n_content']}/{tot['n_tasks']} is formatting, not wrong answers.")
    L.append("")

    def statline(name: str, d: dict, unit: str, ci: Optional[float] = None) -> str:
        if not d:
            return f"| {name} | — |"
        return (f"| {name} | avg {_fmt_ci(d['avg'], ci)}{unit} · p50 {d['p50']}{unit} "
                f"· p95 {d['p95']}{unit} · peak {d['peak']}{unit} |")

    L.append("## Latency & throughput\n")
    L.append("| metric | value |")
    L.append("|---|---|")
    ttft_label = "TTFT (req→first content delta)" if cfg['backend'] == 'api' else "first CLI stdout (spawn-relative)"
    L.append(statline(ttft_label, tot["ttft_s"], "s",
                      _recorded_ci95(tot, tot, "ttft_s")))
    reason_label = "first reasoning delta (spawn-relative)" if cfg['backend'] == 'pi' else "TTFT (req→first reasoning delta)"
    L.append(statline(reason_label, _ttft_reasoning_stats(run), "s"))
    if cfg['backend'] == 'pi':
        L.append(statline("first text delta (spawn-relative)", tot.get('ttft_first_text_event_s', {}), "s"))
        L.append(statline("text stream (delta chunks/s; approximate)", tot.get('content_delta_rate', {}), ""))
    elif cfg['backend'] == 'api':
        L.append(statline("API text delta intervals/s (approximate)", tot.get('content_delta_rate', {}), ""))
    L.append(statline("total latency", tot["total_s"], "s",
                      _recorded_ci95(tot, tot, "total_s")))
    L.append(statline("gen tok/s (all completion tokens)", tot["gen_tps"], "",
                      _recorded_ci95(tot, tot, "gen_tps")))
    L.append(statline("API content chunks/s (approximate)", tot["decode_tps"], ""))
    L.append(statline("overall tok/s (incl. TTFT)", tot["overall_tps"], ""))
    if tot.get("ci95_method") == _CI95_METHOD:
        L.append("\n95% CIs use complete matched repeat means (Student-t, df capped "
                 "at 30); absent with fewer than two repeats or incomplete measurements.")
    L.append("")
    L.append(f"tokens — prompt: **{tot['prompt_tokens']}** · completion: "
             f"**{tot['completion_tokens']}** · total: **{tot['total_tokens']}**\n")

    L.append("## Resources (mean/peak over run)\n")
    if cfg.get("lgtserver"):
        L.append(f"Source: remote llamagputop `{cfg['lgtserver']}` (host-wide snapshots; power may cover only some meters).\n")
    else:
        local_sources = sorted({t.get('resources', {}).get('source')
                                for t in run['tasks']
                                if t.get('resources', {}).get('source')})
        if local_sources:
            L.append(f"Source: local `{', '.join(local_sources)}` (host-wide snapshots).\n")
    errors = sorted({t.get('resources', {}).get('error') for t in run['tasks']
                     if t.get('resources', {}).get('error')})
    for error in errors:
        L.append(f"Sampling warning: {error}\n")
    rc = tot.get("resources_run") or {}
    if "chips" not in rc:  # re-rendering a pre-aggregation run.json
        rc = aggregate_run_resources(run["tasks"])
    L.append("| metric | value |")
    L.append("|---|---|")
    chips = rc.get("chips")

    def fmt_sensor_temp(label: str, d: dict) -> str:
        return (f"| {label} | avg {d.get('avg', '—')} °C · "
                f"min {d.get('min', '—')} °C · peak {d.get('peak', '—')} °C "
                f"(n={d.get('sample_count', '—')}) |")

    if chips:
        for c in chips:
            kind = c.get("kind")
            if kind == "gpu" or (cfg.get("lgtserver") and not kind):
                kind_label = "GPU"
            elif kind == "npu":
                kind_label = "NPU"
            else:
                kind_label = "Accelerator"
            L.append(f"| {kind_label} {c['chip']} utilization % | "
                     f"{c.get('core_pct', {}).get('avg', '—')} avg · "
                     f"{c.get('core_pct', {}).get('peak', '—')} peak |")
            L.append(f"| {kind_label} {c['chip']} memory used | "
                     f"{c.get('mem_used_gb', {}).get('avg', '—')} GB avg · "
                     f"{c.get('mem_used_gb', {}).get('peak', '—')} GB peak |")
            if c.get("mem_total_gb") is not None:
                L.append(f"| {kind_label} {c['chip']} memory total | "
                         f"{c['mem_total_gb']} GB |")
            if c.get("power_w"):
                L.append(f"| {kind_label} {c['chip']} power | {c['power_w'].get('avg', '—')} W avg |")
            temps = c.get("temperatures_c") or {}
            if not temps and c.get("temp_c"):
                legacy = dict(c["temp_c"])
                legacy["sample_count"] = (c.get("sample_counts") or {}).get("temp_c", '—')
                temps = {"temp": legacy}
            if temps:
                for sensor, d in sorted(temps.items()):
                    L.append(fmt_sensor_temp(f"{kind_label} {c['chip']} temp {sensor}", d))
            else:
                L.append(f"| {kind_label} {c['chip']} temp | unavailable |")
    else:
        L.append("| Accelerator telemetry | unavailable (no accelerator samples recorded) |")
    cpu_temps = rc.get("cpu_temperatures_c") or {}
    cpu_sensors = cpu_temps.get("sensors") if isinstance(cpu_temps, dict) else None
    if cpu_sensors:
        for sensor, d in sorted(cpu_sensors.items()):
            L.append(fmt_sensor_temp(f"CPU temp {sensor}", d))
    else:
        L.append("| CPU temp | unavailable |")
    for key, label in (("sys_cpu_pct", "CPU % (system)"),
                       ("ram_used_gb", "RAM used (GB)"),
                       ("page_cache_gb", "page cache (GB)"),
                       ("file_cache_gb", "file cache, excluding reclaimable (GB)"),
                       ("swap_used_gb", "swap used (GB)")):
        d = rc.get(key) or {}
        if d:
            L.append(f"| {label} | {d.get('avg', '—')} avg · {d.get('peak', '—')} peak |")
    L.append("")

    L.append("## Per-task\n")
    L.append("| task | status | total s | ttft s | gen tok/s | API chunks/s | prompt tok | compl tok |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in run["tasks"]:
        ttft = r.get("ttft_s")
        L.append(f"| {r['id']} | {_html_status(r['status'])} | {r.get('total_s')} "
                 f"| {round(ttft, 3) if ttft is not None else None} "
                 f"| {r.get('gen_tps')} | {r.get('decode_tps')} | {r.get('prompt_tokens')} "
                 f"| {r.get('completion_tokens')} |")
    L.append("")
    return "\n".join(L) + "\n"


def _fmt_ci(avg: Any, ci: Any) -> str:
    """'12.3 ±0.4' when a repeat-based CI exists, else just the value."""
    if ci is None:
        return str(avg if avg is not None else "—")
    return f"{avg if avg is not None else '—'} ±{ci}"


def _run_elapsed_s(run: dict) -> Optional[float]:
    """Suite wall-clock seconds for the whole run: the monotonic measurement
    recorded at run end, else the gap between the ISO stamps (legacy runs and
    re-rendered `run.json` files). None when neither is usable."""
    elapsed = run.get("elapsed_s")
    if elapsed is not None:
        return float(elapsed)
    started, finished = run.get("started_at"), run.get("finished_at")
    if not started or not finished:
        return None
    try:
        a = datetime.fromisoformat(started.replace("Z", "+00:00"))
        b = datetime.fromisoformat(finished.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, (b - a).total_seconds())


def _fmt_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{seconds:.1f}s"


def console_summary(run: dict, log: Callable[[str], None] = print) -> None:
    tot = run["totals"]
    elapsed = _run_elapsed_s(run)
    log("\n[llmbench] === summary ===")
    pass_label = _ansi(f"pass: {tot['n_pass']}", "green")
    fail_label = _ansi(f"fail: {tot['n_fail']}", "red")
    log(f"tasks: {tot['n_tasks']}  {pass_label}  {fail_label}  "
        f"error: {tot['n_error']}"
        + (f"  ·  content: {tot['n_content']}/{tot['n_tasks']}"
           if tot.get("n_content") is not None
           and tot["n_content"] != tot["n_pass"] else "")
        + (f"  ·  elapsed: {_fmt_elapsed(elapsed)}" if elapsed is not None else ""))
    for suite, s in sorted(tot["suites"].items()):
        pr = fnum(s["pass_rate"] * 100, 1) if s["pass_rate"] is not None else "—"
        extra = (f" · content {s['content']}/{s['n']}"
                 if s["content"] != s["passed"] else "")
        passed = _ansi(f"{s['passed']}/{s['n']} pass", "green")
        failed = _ansi(f"{s['failed']} fail", "red") if s['failed'] else "0 fail"
        log(f"  {suite:<14} {passed} ({pr}%) {failed}{extra}  "
            f"ttft avg {_fmt_ci(s['ttft_s'].get('avg'), _recorded_ci95(tot, s, 'ttft_s'))}s  "
            f"total avg {_fmt_ci(s['total_s'].get('avg'), _recorded_ci95(tot, s, 'total_s'))}s  "
            f"gen {_fmt_ci(s['gen_tps'].get('avg'), _recorded_ci95(tot, s, 'gen_tps'))} tok/s "
            f"(content {s['decode_tps'].get('avg')})")
    log(f"tokens: {tot['prompt_tokens']} prompt / {tot['completion_tokens']} completion "
        f"/ {tot['total_tokens']} total")


# ---------------------------------------------------------------------------
# sample subcommand (debug / manual monitoring)
# ---------------------------------------------------------------------------

def cmd_sample(args: argparse.Namespace) -> None:
    prober = None if args.lgtserver else NPUProber(args.container)
    source = f"llamagputop {args.lgtserver}" if args.lgtserver else (prober.backend or 'none')
    print(f"[llmbench] sampling for {args.seconds}s every {args.interval}s "
          f"(telemetry: {source})")
    if args.lgtserver and args.container:
        print("[llmbench] --container ignored for remote resource sampling")
    sampler = (RemoteResourceSampler(args.interval, args.lgtserver) if args.lgtserver
               else ResourceSampler(args.interval, prober))
    sampler.start()
    try:
        time.sleep(args.seconds)
    except KeyboardInterrupt:
        pass
    sampler.stop()
    accelerator = ("llamagputop" if args.lgtserver else
                   f"{prober.backend}" + (f" ({prober.container})" if prober.container else ""))
    agg = aggregate_resources(sampler.samples, accelerator)
    source = f"llamagputop {args.lgtserver}" if args.lgtserver else accelerator
    _apply_resource_metadata(agg, sampler, prober, args.lgtserver or "", source)
    print(json.dumps(agg, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _env_int(name: str, fallback: int) -> int:
    """Integer env default that degrades to the fallback instead of raising:
    a typo in LLMBENCH_CONTEXT_TOKENS must not break every subcommand."""
    try:
        return int(os.environ.get(name, "") or fallback)
    except ValueError:
        return fallback


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llmbench",
        description="Non-interactive benchmark harness for locally served models.")
    p.add_argument("--version", action="version", version=f"llmbench {VERSION}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="run benchmark suite(s)")
    pr.add_argument("--backend", choices=BACKENDS, default="api")
    pr.add_argument("--endpoint", default=os.environ.get("LLMBENCH_ENDPOINT",
                                                          "http://127.0.0.1:8000/v1"))
    pr.add_argument("--model", default=os.environ.get("LLMBENCH_MODEL", "qwen3.8"))
    pr.add_argument("--api-key", default=os.environ.get("LLMBENCH_API_KEY", "llmbench"))
    pr.add_argument("--suites", default="",
                    help="comma-separated suite names, 'full' (all suites except "
                         "extra 100k variants), or 'exhaustive' (includes variants); "
                         "default excludes longctx")
    pr.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    pr.add_argument("--repeat", type=int, default=1)
    pr.add_argument("--max-tokens", type=int, default=None,
                    help="output-token budget override (default: backend/server default)")
    pr.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature for the api backend; when the "
                         "flag is omitted the parameter is not sent at all, so "
                         "the endpoint's own configured value applies "
                         "(pass 0 for greedy, as the recorded baselines used)")
    pr.add_argument("--timeout", type=float, default=600.0)
    pr.add_argument("--context-tokens", type=int,
                    default=_env_int("LLMBENCH_CONTEXT_TOKENS", 0),
                    help="the served context window (prompt + output tokens); "
                         "0 = unknown, send every task. When declared, tasks "
                         "that cannot fit are skipped with a logged reason "
                         "instead of drawing a context-length error (and the "
                         "pi backend declares this window to pi)")
    pr.add_argument("--retries", type=int, default=1,
                   help="extra attempts for tasks that ERROR (not for genuine fails); "
                        "default 1")
    pr.add_argument("--concurrency", type=int, default=1,
                   help="tasks in flight at once (load mode; >1 shares the endpoint)")
    pr.add_argument("--sample-interval", type=float, default=2.0)
    pr.add_argument("-lgts", "--lgtserver", type=lgt_address, default=None, metavar="SERVER:PORT",
                    help="sample model-host resources from a llamagputop HTTP wrapper")
    pr.add_argument("-sbe", "--serving-backend", type=serving_backend,
                    default=os.environ.get("LLMBENCH_SERVING_BACKEND"),
                    metavar="NAME",
                    help="explicit model-server execution backend for reporting "
                         "(e.g. vulkan, hip, cuda, metal, cpu; default unset; "
                         "env LLMBENCH_SERVING_BACKEND)")
    pr.add_argument("--no-warmup", dest="warmup", action="store_false",
                    default=True,
                    help="skip the unscored warmup task (default: run one)")
    pr.add_argument("--npu-container", default=os.environ.get("LLMBENCH_NPU_CONTAINER"))
    # per-backend config flags register from the registry (one code path;
    # order = registry order, which matches the historical help layout)
    for _spec in BACKEND_REGISTRY.values():
        for _flag, _default, _help in _spec.flags:
            pr.add_argument(_flag, default=_default, help=_help)
    pr.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "results"))
    pr.set_defaults(func=cmd_run)

    pl = sub.add_parser("list", help="list available suites/tasks")
    pl.set_defaults(func=cmd_list)

    ps = sub.add_parser("sample", help="sample host/accelerator resources for N seconds")
    ps.add_argument("--seconds", type=float, default=10.0)
    ps.add_argument("--interval", type=float, default=2.0)
    ps.add_argument("--container", default=os.environ.get("LLMBENCH_NPU_CONTAINER"))
    ps.add_argument("-lgts", "--lgtserver", type=lgt_address, default=None, metavar="SERVER:PORT",
                    help="sample resources from a llamagputop HTTP wrapper")
    ps.set_defaults(func=cmd_sample)

    prpt = sub.add_parser("report", help="re-render report.md from an existing run dir")
    prpt.add_argument("run_dir")
    prpt.set_defaults(func=cmd_report)

    pc = sub.add_parser("compare", help="compare multiple run dirs side by side")
    pc.add_argument("run_dirs", nargs="+")
    pc.add_argument("--save", default="", help="also write the table to this .md file")
    pc.set_defaults(func=cmd_compare)
    return p


def cmd_list(_: argparse.Namespace) -> None:
    print(f"{'task id':<28} {'verifier':<12} {'backends':<26} context (tokens)")
    for suite_name, tasks_ in SUITES.items():
        print(f"\n[{suite_name}]")
        for t in tasks_:
            bks = ",".join(t.get("backends", BACKENDS))
            # heavy tasks publish their prompt footprint so a caller can gate
            # them with --context-tokens (prompt + --max-tokens must fit)
            need = t.get("min_context_tokens")
            ctx = (f"prompt ~{need:,}, plus output budget and backend scaffolding"
                   if need else "—")
            print(f"  {t['id']:<28} {t['verify']['type']:<12} {bks:<26} {ctx}")


def comparison_warnings(runs: list[tuple[str, dict]]) -> list[str]:
    if len(runs) < 2:
        return []
    warnings = []
    for index, (label, run) in enumerate(runs, 1):
        if not (run.get("workload") or {}).get("fingerprint"):
            warnings.append(f"run {index} ({label}): workload fingerprints unavailable; "
                            "task definitions/scoring cannot be verified")

    def pi_version(run: dict) -> "str | None":
        return ((run.get("host") or {}).get("pi") or {}).get("version")

    recorded = [(index, label, pi_version(run))
                for index, (label, run) in enumerate(runs, 1)
                if run.get("config", {}).get("backend") == "pi"]
    missing = [f"run {i} ({lab})" for i, lab, v in recorded if v is None]
    if missing:
        warnings.append("pi host version data missing for " + ", ".join(missing)
                        + "; a Pi upgrade cannot be separated from a model change")
    versions = {v for _, _, v in recorded if v is not None}
    if len(versions) > 1:
        detail = ", ".join(f"run {i} ({lab}): {v}" for i, lab, v in recorded if v is not None)
        warnings.append(f"pi host version differs between runs ({detail}); "
                        "results may reflect the host upgrade, not the model")

    serving = [(index, label, (run.get("config") or {}).get("serving_backend"))
               for index, (label, run) in enumerate(runs, 1)]
    serving_values = {v for _, _, v in serving if v}
    if len(serving_values) > 1:
        detail = ", ".join(
            f"run {i} ({lab}): {v or 'unset'}" for i, lab, v in serving)
        warnings.append(f"serving backend differs between runs ({detail}); "
                        "results may reflect the server backend, not the model")

    def ids(run: dict) -> set[str]:
        return {r.get("task_id") or r["id"].split("#r", 1)[0] for r in run["tasks"]}

    reference = runs[0][1]
    ref_ids = ids(reference)
    ref_workload = reference.get("workload") or {}
    for index, (label, run) in enumerate(runs[1:], 2):
        task_ids = ids(run)
        if task_ids != ref_ids:
            warnings.append(f"run {index} ({label}): task IDs differ from run 1; "
                            f"only in run 1: {', '.join(sorted(ref_ids - task_ids)) or 'none'}; "
                            f"only in run {index}: {', '.join(sorted(task_ids - ref_ids)) or 'none'}")
        workload = run.get("workload") or {}
        if ref_workload.get("fingerprint") and workload.get("fingerprint"):
            changed = sorted(t for t in ref_ids & task_ids
                             if ref_workload["tasks"].get(t) != workload["tasks"].get(t))
            if changed or ref_workload["scoring_revision"] != workload["scoring_revision"]:
                warnings.append(f"run {index} ({label}): task definitions/scoring differ "
                                f"from run 1: {', '.join(changed) or 'scoring revision changed'}")
    return warnings


def cmd_compare(args: argparse.Namespace) -> None:
    runs = []
    for d in args.run_dirs:
        try:
            with open(os.path.join(d, "run.json")) as f:
                run = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise SystemExit(f"[llmbench] cannot read {d}/run.json: {e}") from e
        cfg = run["config"]
        label = f"{cfg['backend']}/{cfg['model']}"
        runs.append((label, run))

    suites: list[str] = []
    for _, run in runs:
        for s in run["totals"]["suites"]:
            if s not in suites:
                suites.append(s)

    L: list[str] = []
    L.append("# llmbench compare\n")
    for warning in comparison_warnings(runs):
        L.append(f"> WARNING: {warning}\n")
    hdr = "| metric | " + " | ".join(label for label, _ in runs) + " |"
    L.append(hdr)
    L.append("|---|" + "---|" * len(runs))

    def row(name: str, vals: list[str]) -> None:
        L.append(f"| {name} | " + " | ".join(vals) + " |")

    row("workload fingerprint", [(run.get("workload") or {}).get("fingerprint", "unknown")
                                 for _, run in runs])
    for suite in suites:
        vals = []
        for _, run in runs:
            s = run["totals"]["suites"].get(suite)
            if not s:
                vals.append("—")
            elif s["pass_rate"] is None:
                vals.append(f"0/{s['n']} (no verdicts)")
            else:
                vals.append(f"{s['passed']}/{s['n']} "
                            f"({s['pass_rate'] * 100:.1f}%)"
                            + (f" · content {s['content']}/{s['n']}"
                               if s.get("content", s["passed"]) != s["passed"] else ""))
        row(suite, vals)

    def avgp95(run: dict, key: str) -> str:
        d = run["totals"].get(key) or {}
        if not d:
            return "—"
        ci = _recorded_ci95(run["totals"], run["totals"], key)
        return f"avg {_fmt_ci(d.get('avg'), ci)} / p95 {d.get('p95')}"

    row("TTFT (API content; CLI stdout) (s)", [avgp95(run, "ttft_s") for _, run in runs])
    row("TTFT-model (backend event) (s)", [avgp95(run, "ttft_model_s") for _, run in runs])
    row("pi first text delta (spawn-relative s)", [avgp95(run, "ttft_first_text_event_s") if run['config']['backend'] == 'pi' else '—' for _, run in runs])
    row("pi text delta intervals/s (not tokens)", [avgp95(run, "content_delta_rate") if run['config']['backend'] == 'pi' else '—' for _, run in runs])
    row("API text delta intervals/s (not tokens)", [avgp95(run, "content_delta_rate") if run['config']['backend'] == 'api' else '—' for _, run in runs])
    row("total latency (s)", [avgp95(run, "total_s") for _, run in runs])
    row("gen tok/s", [avgp95(run, "gen_tps") for _, run in runs])
    row("API content chunks/s (approximate)", [avgp95(run, "decode_tps") for _, run in runs])

    def src(run: dict) -> str:
        return run["totals"].get("token_source") or _token_source_label(run["tasks"])

    row("prompt tokens",
        [f"{run['totals']['prompt_tokens']} ({src(run)})" for _, run in runs])
    row("completion tokens",
        [f"{run['totals']['completion_tokens']} ({src(run)})" for _, run in runs])
    row("total tokens",
        [f"{run['totals']['total_tokens']} ({src(run)})" for _, run in runs])
    row("n tasks", [str(run["totals"]["n_tasks"]) for _, run in runs])
    row("strict pass", [f"{run['totals']['n_pass']}/{run['totals']['n_tasks']}"
                        for _, run in runs])
    row("value delivered", [f"{run['totals'].get('n_content', run['totals']['n_pass'])}"
                            f"/{run['totals']['n_tasks']}" for _, run in runs])

    L.append("")
    L.append("_TTFT-model measures request/spawn to first model-originated output; "
             "CLI startup remains included and event granularity differs. "
             "Tokens: `server` = backend-reported (CLI backends include their harness "
             "system prompt, cumulative over the task's internal API calls); "
             "`estimated` = ~4 chars/token of the task prompt only (dsh). "
             "Matching fingerprints establish task definitions/scoring, not identical "
             "model, server, or sampling settings. Shown ± intervals are Student-t 95% "
             "half-widths over complete matched repeat means (df capped at 30); legacy "
             "pooled-task intervals are omitted._")

    table = "\n".join(L)
    print(table)
    if args.save:
        with open(args.save, "w") as f:
            f.write(table + "\n")
        print(f"[llmbench] wrote {args.save}")


def cmd_report(args: argparse.Namespace) -> None:
    path = os.path.join(args.run_dir, "run.json")
    try:
        with open(path) as f:
            run = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"[llmbench] cannot read {path}: {e}") from e
    os.makedirs(args.run_dir, exist_ok=True)
    with open(os.path.join(args.run_dir, "report.md"), "w") as f:
        f.write(render_report_md(run))
    console_summary(run)
    print(f"[llmbench] re-rendered {args.run_dir}/report.md")


def cmd_run(args: argparse.Namespace) -> None:
    if not args.endpoint.startswith(("http://", "https://")):
        print(f"[llmbench] --endpoint must be an http(s) URL, "
              f"got {args.endpoint!r}", file=sys.stderr)
        sys.exit(2)
    cfg = RunConfig(
        backend=args.backend, model=args.model, endpoint=args.endpoint,
        api_key=args.api_key,
        suites=[s for s in args.suites.split(",") if s],
        tasks=[t for t in args.tasks.split(",") if t],
        repeat=args.repeat, max_tokens=args.max_tokens,
        temperature=args.temperature, timeout=args.timeout,
        sample_interval=args.sample_interval,
        retries=args.retries, concurrency=args.concurrency,
        warmup=args.warmup, npu_container=args.npu_container, lgtserver=args.lgtserver,
        serving_backend=args.serving_backend,
        dsh_api_key_env=args.dsh_api_key_env,
        codex_provider=args.codex_provider,
        pi_tools=args.pi_tools,
        pi_thinking=args.pi_thinking,
        context_tokens=args.context_tokens,
    )
    out_dir = os.path.join(args.out, cfg.out_id)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[llmbench] run {cfg.out_id} → {out_dir}")
    run = run_suite(cfg, out_dir)
    write_outputs(run, out_dir)
    console_summary(run)


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
