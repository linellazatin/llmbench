# Changelog

## 0.6.0

### Added

- Native Linux `amdgpu` sysfs/hwmon resource collector keyed by physical PCI BDF, with `rocm-smi` as the corrected fallback. GPU utilization, VRAM used/total, memory busy, temperature sensors (`edge`, `junction`, `mem`), and available power are collected without extra Python packages, sudo, or ROCm bindings.
- CPU thermal collection from verified hwmon `k10temp` labels (`Tctl`, `Tccd1`), kept separate per sensor.
- Per-sensor CPU and GPU temperature reporting in `run.json`, `report.md`, and standalone `sample` output: each hardware sensor has its own `min`, `avg`, and `peak`/max in °C with valid sample counts. Missing sensors show explicit unavailable status instead of zero.
- Explicit local telemetry metadata: collector `source`, `status` (`ok`/`partial`/`unavailable`/`disabled`), bounded errors/warnings, successful GPU snapshot count, last-success timestamp, per-metric sample counts, and CPU temperature status.
- Complete `README.md` prerequisite/tool installation matrix covering core harness, all backends, Linux/AMD/NVIDIA/Ascend telemetry, CPU thermal sensors, remote wrapper, workflow/Node.js requirements, and development tests.
- Added explicit `-sbe` / `--serving-backend` (or `LLMBENCH_SERVING_BACKEND`) for the model-server execution backend (`vulkan`, `hip`, `cuda`, etc.). It is stored as `config.serving_backend`, shown in reports when set, and `compare` warns when two runs explicitly specify differing values; it is never inferred from telemetry or the client backend.

### Fixed

- Corrected the broken `rocm-smi` CSV parser on AMD hosts: accepts `cardN` device IDs, maps columns by header name, includes `--showbus`/`--showtemp`, converts memory bytes to MiB, reads used/total VRAM in the correct order, validates values, treats `N/A`/blank as null, checks nonzero exits/timeouts, and reports diagnostics instead of silently returning `None`.
- Local accelerator report rows now use the real device kind (`GPU`/`NPU`/`Accelerator`) instead of labeling all non-remote accelerators as NPU.
- The report host line now labels the detected sampler as `telemetry:` instead of `accel:`; new runs record `host.telemetry` while `host.accelerator` remains as a legacy compatibility alias and historic runs still render.
- GPU snapshot reuse is bounded by freshness; stale readings are not attached indefinitely while CPU/RAM sampling continues.

### Changed

- Resource aggregation preserves per-device total memory (`mem_total_gb`), `temperatures_c` per sensor with sample counts, host-level `cpu_temperatures_c`, and per-field sample counts through run-level merging. Additive fields remain compatible with historic runs; historical artifacts are unchanged and cannot be retroactively populated with GPU measurements.
- `metrics_legend` documents resource temperature fields, units, and unavailable-value semantics.

## 0.5.1

### Added

- Added new single drop-in `prompts/`
  - **autumn-valley**: interactive 3D diorama titled "Autumn Valley Railway" in a single html file using `three.js`
  - **copperline**: playable, zero-dependency, deterministic factory-logistics and power-grid simulation game
- The pi backend now records the resolved pi executable and its `--version` before warmup in `run.json` (`host.pi`) and `report.md`; `compare` warns when the pi host version is missing or differs between runs, so a Pi upgrade can be told apart from a model change without touching workload fingerprints
- A failed, unreadable, or invalid Pi version probe leaves the recorded version unknown without aborting the benchmark

## 0.5.0

### Added

- Added new suites `workflow_decision` (six JSON decision tasks on API and pi) and `workflow_patch` (two file repairs on pi, with Node.js required for the JavaScript task).
  - Both are included in default, full and exhaustive runs on eligible backends; existing task fingerprints are unchanged, but native workflow fingerprints differ from adapter runs.
- Added extra `prompts/` dir that contains:
  - `interior-design-tool`: full testing prompt suite with specific assets for a uniform assessment
  - `svg-tests`: simple & straightforward set of requirements/prompts for svg creation + snake game tests
- Output now prints the suite wall clock as its own row under the start/finish stamps in `report.md`, matching the console summary; runs recorded without `elapsed_s` derive it from those stamps when re-rendered.
- Added pi thinking and text event timings and an explicitly approximate text-delta rate without treating events as tokens. API runs also record the corresponding request-relative content timing and interval-based rate.
- Added opt-in `--lgtserver` / `-lgts` remote host resource sampling for `run` and `sample` (see [Resource sampling - llamagputop HTTP wrapper](README.md#resource-sampling)).

### Changed

- Clarify CLI timing origins and preserve unavailable metrics as null.
- Include pi cache-read and cache-write input tokens in prompt totals; estimate task usage when any assistant turn lacks usable usage.

## 0.4.1

### Changed

- Updated `tools/search` to request an explicit web search for the latest stable Python release. Its call scoring is unchanged; its task fingerprint changes, so comparisons with older runs warn.

## 0.4.0

### Added

- Added pi backend support for the `tools` suite using task-specific extension tools and scoring.
  - Validated against controlled local endpoint and a live model.
  - `tools` task fingerprints change because their backend allowlist now includes pi.

## 0.3.1

### Added

- SHA-256 task/workload fingerprints with a shared scoring revision, effective-suite recording, and nonblocking comparison warnings for changed task IDs/definitions or unknown legacy fingerprints.
- Four opt-in long-context tasks: early/late ~100k-token retrieval with new seeds, ~32k-token aggregation, and ~32k-token two-hop lookup with plausible decoys. The existing retrieval prompts and per-prompt ceiling are unchanged by this expansion; the inventory is now 63 tasks.

### Changed

- `--suites full` now excludes extra `longctx/needle-100k-*` variants; `--suites exhaustive` includes them alongside everything in full. Explicit longctx-suite/task selection and backend/context gates remain supported.
- Moved all test scripts into the `tests/` package; run selftests from the repository root with `python3 -m tests.selftest`. Unittest discovery remains supported.
- Confidence intervals now use `Student-t intervals` over complete matched repeat means, not pooled different-task measurements. Single repeats and incomplete metric/task coverage have no CI; legacy intervals are not presented as repeatability estimates. Reports and comparisons show the new intervals when available.

### Fixed

- Resized and renamed the heavy long-context task to `longctx/needle-100k` (~103.2k estimated prompt tokens), with updated context-boundary tests and documentation.
- Enforced JSON-only parsing, numeric types, list-item types, required tool argument schemas, and the requested email body.
- Required successful test-process exits, expected nonzero test counts, out-of-band embedded-runner summaries, and unchanged protected test files. Generated code still requires host isolation; these checks are not a security sandbox.
- Included reasoning time in API all-completion throughput while keeping content TTFT separate.
- Rejected incomplete API streams, stopped reading at `[DONE]`, rejected nonzero CLI exits with partial text, and enforced deadlines during large stdin feeds.
- Aggregated resource reports across all tasks with sample-weighted means and actual extrema, including when re-rendering older results.
- Scoring fixes and the resized long-context workload change comparability with earlier results. Historical result files are unchanged.

## 0.3.0

### Added

- **`opencode` backend** - drives OpenCode v2 with an in-memory provider overlay and explicit model selection.
  - Supports agentic suites (code, file ops, shell commands), server-side token usage from step events, and large prompts via stdin.
  - The overlay configures an OpenAI-compatible provider without writing a config file. OpenCode may still load other configuration.

## 0.2.1

### Changed

- Removed the 4096-token default for `--max-tokens`; omitted API `max_tokens` and pi overlay `maxTokens` when unset, preserving backend/server defaults. Reserved output headroom in context gating only for explicit budgets; unset budgets provided no headroom guarantee.

### Fixed

- Prevented orphaned CLI requests after interruption or exceptional exits by killing active process groups, reaping children, joining output readers, and closing streams.

### Tests

- Added real-subprocess checks for interruption after spawn and during output processing, normal exits, and timeouts.
