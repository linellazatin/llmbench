# llmbench

Non-interactive benchmark harness for locally served models. Drives a model through a deterministic, offline task suite and records **quality** (pass/fail verdicts), **latency** (TTFT), **throughput** (tok/s), **token consumption**, and **resource usage** (accelerator utilization and memory, per-sensor CPU/GPU temperatures, power where available, CPU, RAM, page cache, swap) — with both machine-readable (`run.json`) and human-readable (`report.md`) output.

The Python harness uses only the standard library (Python 3.10+). The detected telemetry collector is shown as `telemetry:` in reports; pass `-sbe vulkan` (or `--serving-backend vulkan`, or set `LLMBENCH_SERVING_BACKEND=vulkan`) to record the model-server backend separately. Keep the bundled `tools/workflow/` directory alongside `llmbench.py` and `tools/pi_tools.ts` for the pi `tools` suite. The JavaScript workflow patch task also requires Node.js on PATH.

## Prerequisites and required tools

No Python packages need to be installed; `pip` is not required. Use this matrix to install only the tooling for the capabilities you need:

| Capability | Required installation / access |
|---|---|
| Core harness (`run`, `list`, `report`, `compare`, `sample`) | Python 3.10+ standard library; POSIX shell (`bash` for the example `run-all.sh`) and standard coreutils for task setup/verifiers |
| Local Linux CPU/RAM/page-cache/swap telemetry | Linux `/proc` mounted and readable as the normal user (`/proc/stat`, `/proc/meminfo`) |
| Native AMD GPU telemetry | Linux kernel `amdgpu` driver exposing `/sys/bus/pci/devices/<BDF>/` and hwmon (`gpu_busy_percent`, `mem_info_vram_*`, `temp*`, optional power); normal user read access. No sudo, ROCm Python bindings, PyTorch, or `pip` packages required |
| CPU temperature telemetry | Linux hwmon `k10temp` exposing `Tctl`/`Tccd1` (verified on the reference host); normal user read access. If absent, the report says CPU temperature unavailable |
| AMD SMI fallback | `rocm-smi` from the ROCm SMI package on `PATH` (used when native `amdgpu` sysfs baseline telemetry is unavailable) |
| NVIDIA telemetry | `nvidia-smi` on `PATH` |
| Ascend NPU telemetry | `docker` on `PATH` plus a reachable container exposing `npu-smi`; select it with `--npu-container NAME` or `LLMBENCH_NPU_CONTAINER=NAME` (host `npu-smi` is not used) |
| Explicit remote telemetry | A running llamagputop HTTP wrapper on the model host and network access to its `host:port`; optional `curl` for manual `/health` and `/stats` checks. No local fallback occurs |
| `api` backend | Any OpenAI-compatible HTTP endpoint (for example vLLM or `llama-server`); no local backend binary |
| `pi` backend | `pi` on `PATH`; keep bundled `tools/pi_tools.ts` and `tools/workflow/` alongside `llmbench.py` |
| `dsh` backend | `dsh` on `PATH` |
| `codex` backend | `codex` on `PATH` |
| `claude` backend | `claude` on `PATH`; `git` on `PATH` is used when available to resolve the project root |
| `opencode` backend | Compatible OpenCode v2 `opencode` on `PATH` |
| Coding/agentic/workflow suites | `python3` and standard shell utilities on `PATH`; Node.js on `PATH` for the JavaScript `workflow_patch` task; bundled `tools/workflow/` retained |
| Development/tests | Python 3.10+ `unittest` (`python3 -m unittest discover -s tests`); no GPU/NPU hardware required for the unit suite |
| Usage audit proxy / dsh correlation | `python3` only (`tools/usage_proxy.py`, `tools/dsh_usage_corr.py` are stdlib-only) |

All telemetry is best-effort: missing tools, permissions, or sensors never fail a benchmark task or scoring, but they are recorded explicitly as unavailable/partial with warnings rather than fabricated zeros.

## Quick start

```bash
# run the smoke suite against the local vLLM endpoint (OpenAI-compatible API)
# -- adjust --endpoint/--model to your server: any OpenAI-compatible engine
# works (vLLM, llama.cpp llama-server, Ollama /v1, cloud); the preflight
# line tells you before the first task whether the endpoint is up and the
# model is listed
# optional: record the model-server execution backend separately with
# -sbe vulkan (or LLMBENCH_SERVING_BACKEND=vulkan); it is never inferred
python3 llmbench.py run --backend api --endpoint http://127.0.0.1:8000/v1 --model qwen3.8 --suites smoke

# run suites through the agentic CLI backends instead
# (same endpoint/model, from flags or the LLMBENCH_* env vars)
python3 llmbench.py run --backend codex --suites agentic
python3 llmbench.py run --backend dsh --suites reasoning,spatial
python3 llmbench.py run --backend opencode --suites reasoning,coding
python3 llmbench.py run --backend pi --suites reasoning,coding

# browse tasks, re-render a report, compare runs, or monitor resources standalone
python3 llmbench.py list
python3 llmbench.py report results/<run-id>
python3 llmbench.py compare results/<run-a> results/<run-b>
python3 llmbench.py sample --seconds 30
```

Each `run` writes to `results/<timestamp>_<model>_<backend>/`:

| file | what |
|---|---|
| `run.json` | machine-readable results (schema v1): config, effective-workload/task fingerprints, host, per-task metrics, verdicts, resource aggregates, `metrics_legend`, run-level `elapsed_s` |
| `report.md` | human-readable report (suite wall clock, scorecard, latency/throughput, per-chip utilization/memory/power and per-sensor CPU/GPU temperature rows, per-task table); the host line labels the detected collector `telemetry:` and shows `serving backend:` only when explicitly configured |
| `tasks/<id>.md` | per-task prompt, reasoning, response, verdict |
| `tasks/<id>.samples.jsonl` | raw per-interval resource samples |

## Backends

| backend | status | how |
|---|---|---|
| `api` | ✅ | direct streaming `/chat/completions` against an OpenAI-compatible endpoint — cleanest TTFT/tok/s/token numbers (ground truth); reference backend for the `tools` suite (OpenAI `tools` parameter) |
| `dsh` | ✅ | `dsh --profile headless --patch <overlay>`; the per-run overlay defines a **self-contained provider** (`baseURL` from `--endpoint`, key from `--dsh-api-key-env`, model) plus default-model routing — so `--endpoint` is honored and `~/.dsh/settings.yaml` is never touched. Prints the final assistant message, no usage → tokens estimated (~4 chars/token, `token_source=estimate`) |
| `codex` | ✅ | `codex exec --json` with `-c` provider overrides pointing at the local endpoint; JSONL events, per-turn `usage` (server-side tokens) |
| `claude` | ✅ | `claude -p --output-format stream-json --verbose` → `ANTHROPIC_BASE_URL` = endpoint minus `/v1`. **No bridge needed: vLLM ≥ 0.23 serves the Anthropic `/v1/messages` protocol natively** (verified non-streaming + streaming SSE incl. `thinking` blocks). Server-side tokens from the `result` event |
| `pi` | ✅ | `pi --mode json --no-session --provider llmbench --model <m> --api-key <k>`; the per-run agent dir under the task scratch (`PI_CODING_AGENT_DIR`) holds a self-contained `models.json` provider (`baseUrl` from `--endpoint`, model, key) — `~/.pi/agent` is never touched, and a bare scratch dir triggers no trust prompt. **No trust/permission plumbing needed** (unlike claude): pi runs tools without per-call approval in one-shot mode. Server-side tokens from per-response `usage` events. `--pi-tools <list>` pins pi's toolset (isolation parity with the claude allowlist; default = pi's full toolset). `--pi-thinking <level>` sets pi's thinking level (parity knob; default = model default; on qwen-style vLLM models the level maps to `enable_thinking`: off disables, other levels force on), and thinking text is captured into the task `.md` Reasoning section (artifact parity with the api backend) |
| `opencode` | ✅ | `opencode run --standalone --format json --auto --archived -m llmbench/<model>` with an in-memory provider configuration. Requires a compatible OpenCode v2 installation and an OpenAI-compatible endpoint. |

`config.backend` is the **client adapter** (the table above), not the model-server execution backend. Record the server backend separately with `-sbe` / `--serving-backend` or `LLMBENCH_SERVING_BACKEND` when you need it in reports and comparisons.

CLI backends run the model as a **full agent**: they get a working directory (the per-task scratch dir) plus shell/file tools, which is what the `agentic` suite exercises. The OpenCode backend requires independent live validation against the target endpoint.

Claude-specific plumbing (non-interactive agentic as root):

- `--dangerously-skip-permissions` is refused for root, so instead each task gets a project-level allowlist (`<scratch>/.claude/settings.json` with `permissions.allow: Bash/Read/Write/Edit`) **and** a pre-accepted trust entry for the scratch path in `~/.claude.json` (`projects["<scratch>"].hasTrustDialogAccepted = true`) — the documented workaround for the untrusted-workspace gate. The trust file is read-modify-written atomically per task, and the entry is removed again when the task finishes. Caveat: the allowlist grants the benchmarked model full `Bash`/`Write` access in the scratch dir — fine on an isolated bench host, not on a machine with anything you care about.

## Using llmbench per backend — walkthrough & command reference

Every backend shares the same `run` command surface. What differs per backend: (a) the CLI invocation and environment the harness assembles, (b) which suites are admissible, (c) the backend-specific flags, and (d) which shared flags actually take effect on the wire. The shared table below lists every flag with its full value space once; each backend table then covers its specifics and the differences.

Current task inventory (71 tasks total): `smoke` 3 · `reasoning` 8 · `spatial` 8 · `ifeval` 8 · `coding` 8 · `tools` 8 · `agentic` 5 · `mullang` 8 · `longctx` 7 (opt-in) · `workflow_decision` 6 · `workflow_patch` 2. `list` prints them with verifiers, per-task backend gates, and — for the heavy tiers — the context window they need.

### Shared `run` flags (all backends)

| flag | values | default | notes |
|---|---|---|---|
| `--backend` | `api` \| `dsh` \| `codex` \| `claude` \| `opencode` \| `pi` | `api` | |
| `--endpoint` | any `http(s)://` URL (validated; fail-fast exit 2 otherwise), e.g. `http://127.0.0.1:8000/v1` | `$LLMBENCH_ENDPOINT` or `http://127.0.0.1:8000/v1` | the API root the backend talks to |
| `--model` | any model id the endpoint serves | `$LLMBENCH_MODEL` or `qwen3.8` | for CLI backends also the model name handed to the CLI |
| `--api-key` | any string | `$LLMBENCH_API_KEY` or `llmbench` | vLLM ignores it, but it is still sent |
| `--suites` | comma-separated suite names, `full`, or `exhaustive` | all except `longctx` | `full` includes longctx except extra `needle-100k-*` variants; `exhaustive` adds those variants. Backend/context gates still apply |
| `--tasks` | comma-separated task ids (see `list`), e.g. `reasoning/knights-knaves,coding/caesar` | all in the selected suites | implies the tasks' suites — this is how `longctx` is reachable |
| `--repeat` | int ≥ 1 | `1` | ≥ 2 complete matched repeats enable Student-t 95% CIs over repeat means (`*_ci95`); task-to-task variation is not treated as repeatability |
| `--max-tokens` | int | **unset** | **effective on `api` and `pi` only**. Optional output-budget override; omitted from API requests and pi's model overlay unless explicitly passed. API uses the server default; pi uses its native default (16,384 in pi 1.4.0, subject to context clamping). Only an explicit value adds an output reservation to context gating |
| `--temperature` | float | **unset** | **effective on `api` only.** Unset = the parameter is *omitted from the request*, so the endpoint's own configured sampling applies. Pass `--temperature 0` for greedy decoding (what the recorded baselines used). Endpoints that reject the key outright (OpenAI-style reasoning models) are only benchmarkable while it is unset |
| `--timeout` | float, seconds | `600` | per-task wall limit on every backend (`api` re-arms the socket timeout so a slow-but-trickling stream is still cut; CLIs kill the process tree); a timeout is an `error` (→ retried) |
| `--context-tokens` | int | `0` (= `$LLMBENCH_CONTEXT_TOKENS`, 0 = unknown) | the served window in tokens (prompt + output). When declared, tasks whose prompt + any explicit `--max-tokens` reservation cannot fit are **skipped with a logged reason** instead of drawing a context-length error, and `pi` declares this window in its generated `models.json`. Estimates are worst-case (see the Context gating note): a skip line always shows its own arithmetic |
| `--retries` | int ≥ 0 | `1` | extra attempts for tasks that **error** only — a verifier fail is a real verdict and is never retried |
| `--concurrency` | int ≥ 1 | `1` | load mode: N tasks in flight, each keeping its own resource sampler; the shared endpoint is the load target — run backends sequentially, never in parallel |
| `--sample-interval` | float, seconds | `2.0` | resource-sampling cadence during each task |
| `--no-warmup` | flag (no value) | warmup runs | skip the single unscored warmup call (one chat request on `api`; a first-pass smoke task on CLI backends) |
| `--npu-container` | docker container name | `$LLMBENCH_NPU_CONTAINER`, else none | NPU state via `docker exec <c> npu-smi info` (NPU-in-container hosts) |
| `-sbe`, `--serving-backend` | short lowercase token (e.g. `vulkan`, `hip`, `cuda`, `metal`, `cpu`) | `$LLMBENCH_SERVING_BACKEND`, else unset | explicit model-server execution backend recorded in `config.serving_backend` and shown in reports; never inferred from telemetry or the client backend |
| `--out` | directory | `<script dir>/results` | run dirs are created under it |

### Other commands

| command | exact form | notes |
|---|---|---|
| `list` | `python3 llmbench.py list` | every suite/task with verifier and backend gates |
| `sample` | `python3 llmbench.py sample [--seconds S] [--interval I] [--container C] [--lgtserver HOST:PORT]` | standalone resource monitor (defaults: 10 s, 2.0 s, env container); prints source/status/coverage and per-sensor temperatures as JSON |
| `report` | `python3 llmbench.py report <run_dir>` | re-render `report.md` from an existing `run.json` |
| `compare` | `python3 llmbench.py compare <run_dir>... [--save FILE.md]` | side-by-side results with nonblocking workload mismatch/legacy warnings and a serving-backend mismatch warning when two runs explicitly specify different values; `--save` preserves the warnings and table |

### Workload identity and comparisons

New runs record SHA-256 fingerprints for each task and the effective selected workload, plus a shared scoring revision. The client adapter is `config.backend`; an explicit model-server execution backend can be recorded separately with `-sbe` / `--serving-backend` (or `LLMBENCH_SERVING_BACKEND`) as `config.serving_backend`, while host telemetry collection is recorded under `host.telemetry` (legacy `host.accelerator` retained for compatibility). `compare` warns when two runs explicitly specify differing serving backends; historic runs without the field do not trigger that warning. Fingerprints cover prompts, system instructions, tool schemas, setup files, verifier specifications, and task metadata; Python executable paths in test commands are normalized. Repeats, model names, endpoints, and sampling settings are not part of task identity. `compare` warns when observed task IDs differ, shared task definitions/scoring differ, or legacy fingerprints are unavailable. It never reconstructs historical fingerprints from today's source. Pi backend runs record the resolved pi executable and its version under `host.pi` in `run.json`. If `pi --version` fails, times out, or returns unreadable or invalid output, the benchmark continues with `host.pi.version` set to `null`. `compare` warns when a pi host version is unavailable or differs between compared pi runs, so a Pi upgrade can be told apart from a model change. Matching fingerprints do not establish identical model/server/sampling settings. Maintainers must bump `SCORING_REVISION` when shared verifier semantics change; task-definition changes are hashed automatically.

### Usage proxy — measuring true token cost for any backend

For CLIs that don't report usage (notably `dsh`), or to audit server-side usage of any backend, run a loopback usage-logging proxy between the harness and the engine:

```bash
# 1. start the proxy (forwards to 127.0.0.1:8000, appends one JSON record per request)
python3 tools/usage_proxy.py --port 8001 --log results/proxy-usage.jsonl &

# 2. run llmbench as usual, pointing the endpoint at the proxy
python3 llmbench.py run --backend dsh --endpoint http://127.0.0.1:8001/v1

# 3. dsh only: correlate the captured calls to tasks (prints per-task/suite totals,
#    writes <run_dir>/../dsh-proxy/measured.json)
python3 tools/dsh_usage_corr.py results/<run_dir> results/proxy-usage.jsonl
```

| item | value |
|---|---|
| what it does | transparent forwarder to `--upstream-host --upstream-port` (default `127.0.0.1:8000`); model names, auth, bodies and streaming pass through unchanged |
| usage capture | non-streaming: `usage` from the response body (included by default); streaming: injects `stream_options.include_usage` and captures the engine's final usage chunk — the client's stream is otherwise untouched |
| log records | one JSON line per request: epoch time, path, status, model, stream flag, prompt/completion/total tokens, and the last user message (`user_full` + head/tail) as a fingerprint for task correlation |
| overhead | loopback, per-connection; task latency in the measured dsh runs was indistinguishable from the direct runs |
| note | keep a single client per log — `dsh_usage_corr.py` attributes calls to tasks by prompt fingerprint + temporal order, which assumes the harness is the only caller. For other backends the raw JSONL is enough: records are time-ordered, one per internal API call |

Reference run: dsh through the proxy on 2026-10-14 (`results/20261014-160020_qwen3.8_dsh`) — 129 captured calls, 778.6k measured total tokens vs the harness's 8.6k visible-text estimate (see the dsh table above).

### api — reference backend

No CLI binary needed; streams `/chat/completions` directly.

```bash
python3 llmbench.py run --backend api --suites smoke      # 3 tasks — sanity
python3 llmbench.py run --backend api                    # 57 tasks (longctx opt-in; agentic and workflow_patch unavailable)
python3 llmbench.py run --backend api --suites full      # 62 admissible tasks, including 5 longctx tasks
python3 llmbench.py run --backend api --suites exhaustive # 64 admissible tasks, including all 7 longctx tasks
python3 llmbench.py run --backend api --suites longctx   # 7 retrieval/aggregation/multi-hop tasks
python3 llmbench.py run --backend api --suites longctx --context-tokens 131072  # gate to the served window
python3 llmbench.py run --backend api --tasks reasoning/knights-knaves,coding/caesar
python3 llmbench.py run --backend api --max-tokens 1024 --temperature 0.2 --suites smoke
```

| item | value |
|---|---|
| invocation | `POST <endpoint>/chat/completions` — streaming, `stream_options.include_usage`, `Bearer` auth. Works against any OpenAI-compatible engine (vLLM, llama.cpp `llama-server`, Ollama `:11434/v1`, cloud) — `/models` preflight warns if the endpoint is down or the model is unlisted |
| backend-specific flags | — (none) |
| reasoning | both delta field conventions captured — `reasoning` and `reasoning_content` (engines differ); lands in the task `.md` Reasoning section and sets `ttft_first_reasoning_s` |
| suites | 9 of 11 (all except `agentic` and `workflow_patch`): 62 with `full`, 64 with `exhaustive`, 57 by default (`longctx` opt-in) |
| shared flags effective | `--max-tokens` ✓, `--temperature` ✓ when passed (the only backend for both; omitted from the request when the flag is unset), `--context-tokens` ✓ (screens over-sized tasks before sending) |
| tokens / latency | server `usage` (final chunk); `ttft_s` = request → first content token — cleanest numbers, no harness overhead. If the engine reports no streamed usage, tokens fall back to the ~4 chars/token estimate (`token_source=estimate`, as on CLI backends) |

### dsh

Requires the `dsh` CLI on PATH.

```bash
python3 llmbench.py run --backend dsh --suites smoke
python3 llmbench.py run --backend dsh                       # 48 tasks; backend gates apply
python3 llmbench.py run --backend dsh --suites agentic
python3 llmbench.py run --backend dsh --dsh-api-key-env MY_OTHER_KEY_ENV --suites smoke
```

| item | value |
|---|---|
| invocation | `dsh --profile headless --patch <scratch>/llmbench.patch.yaml <prompt>` (one task per process; prompt as final argv) |
| per-run overlay | the patch defines a self-contained provider `llmbench` (`baseURL` = `--endpoint`, `api: openai-completions`, `apiKeyEnv`) plus default-model routing → `~/.dsh/settings.yaml` is never touched |
| env set | `<--dsh-api-key-env>` = `--api-key` |
| backend-specific flags | `--dsh-api-key-env <NAME>` — name of the env var dsh's per-run provider reads the key from; any non-empty string (default `MY_GATEWAY_API_KEY`) |
| suites | 7 of 11 (excludes `tools`, `longctx`, `workflow_decision`, and `workflow_patch`) = 48 tasks |
| shared flags effective | `--max-tokens` ✗, `--temperature` ✗ (no knobs wired for this CLI), `--context-tokens` ✓ (selection gate only) |
| tokens / latency | **estimated** (~4 chars/token of the prompt only, `token_source=estimate`) — dsh prints no usage; stdout-buffered (it *does* stream over the wire — SSE incl. thinking — but prints only the final message), so `ttft_model_s` = final message (TTFT ≈ total). True usage is measurable through the loopback usage-logging proxy `tools/usage_proxy.py` (+ `tools/dsh_usage_corr.py` for request→task correlation): measured 2026-10-14, run `results/20261014-160020_qwen3.8_dsh`, dsh's real cost is 778.6k total tokens / 48 tasks (~15.7k prompt/task — a ~170-token session-title call + ≥1 agent call with ~8.9k of dsh scaffolding each) |

### codex

Requires the `codex` CLI on PATH.

```bash
python3 llmbench.py run --backend codex --suites smoke
python3 llmbench.py run --backend codex                     # 48 tasks; backend gates apply
python3 llmbench.py run --backend codex --suites agentic    # file ops, shell, fixing a failing unit test
python3 llmbench.py run --backend codex --codex-provider vllm
```

| item | value |
|---|---|
| invocation | `codex exec --json --skip-git-repo-check --ephemeral -C <scratch> -m <model> -c model_provider=<p> -c model_providers.<p>.base_url=<endpoint> -c model_providers.<p>.name=<p> --dangerously-bypass-approvals-and-sandbox <prompt>` |
| env set | `OPENAI_API_KEY` = `--api-key` |
| backend-specific flags | `--codex-provider <NAME>` — the `model_providers` entry name; the harness sets its `base_url`/`name` inline via `-c`, so no pre-existing codex config entry is needed (any string; default `$LLMBENCH_CODEX_PROVIDER` or `vllm`) |
| suites | 7 (same as dsh) = 48 tasks |
| shared flags effective | `--max-tokens` ✗, `--temperature` ✗, `--context-tokens` ✓ (selection gate only) |
| tokens / latency | server `usage` from `turn.completed` (cumulative over the task's turns); `ttft_model_s` = first `item.*` event; JSONL stream — events surface in the task `.md` `CLI events` section |

### claude

Requires the `claude` CLI on PATH.

```bash
python3 llmbench.py run --backend claude --suites smoke
python3 llmbench.py run --backend claude                   # 48 tasks; backend gates apply
python3 llmbench.py run --backend claude --suites agentic
```

| item | value |
|---|---|
| invocation | `claude -p --output-format stream-json --verbose --model <m> --no-session-persistence <prompt>` (`+ --append-system-prompt <sys>` for tasks with a system prompt) |
| env set | `ANTHROPIC_BASE_URL` = `--endpoint` minus the trailing `/v1`; `ANTHROPIC_AUTH_TOKEN` = `ANTHROPIC_API_KEY` = `--api-key` |
| backend-specific flags | — (none) |
| suites | 7 (same as dsh) = 48 tasks |
| shared flags effective | `--max-tokens` ✗, `--temperature` ✗, `--context-tokens` ✓ (selection gate only) |
| tokens / latency | server `usage` from the `result` event; vLLM ≥ 0.23 serves the Anthropic `/v1/messages` protocol natively (no bridge) |
| notes | per-task trust plumbing is automatic (scratch allowlist + temporary `~/.claude.json` entry, removed after the task) — see the Backends section |

### pi

Requires pi on PATH for the `tools` suite. The integration was exercised against a controlled local endpoint and a live model.

```bash
python3 llmbench.py run --backend pi --suites smoke
python3 llmbench.py run --backend pi                        # 64 tasks; longctx opt-in
python3 llmbench.py run --backend pi --suites tools          # 8 synthetic function-call tasks
python3 llmbench.py run --backend pi --suites full           # 69 admissible tasks
python3 llmbench.py run --backend pi --suites exhaustive     # 71 admissible tasks
python3 llmbench.py run --backend pi --suites longctx        # large prompts ride pi's stdin
python3 llmbench.py run --backend pi --tasks longctx/needle-100k
python3 llmbench.py run --backend pi --pi-tools read,bash --suites smoke
python3 llmbench.py run --backend pi --pi-thinking off --suites smoke
```

| item | value |
|---|---|
| invocation | `pi --mode json --no-session --provider llmbench --model <m> --api-key <k>` (`+ --append-system-prompt <sys>`, `--tools <list>`, `--thinking <level>` as applicable) `-- <prompt>`; prompts > 96 000 chars are piped via **stdin** instead of argv (Linux per-argument limit), system prompt travels inside that text |
| per-run overlay | `PI_CODING_AGENT_DIR` = `<scratch>/.pi-agent` holding a self-contained `models.json` (provider `llmbench`, `api: openai-completions`, `maxTokens` included only for an explicit `--max-tokens`, `contextWindow` from `--context-tokens` or 262 144 when undeclared) → `~/.pi/agent` is never touched, no trust prompt |
| backend-specific flags | `--pi-tools <list>` — pi's tool allowlist; entries are the built-in tool names `read,write,edit,bash,grep,find,ls` (glob patterns with `*` work; `+name`/`-name` add/remove against the default set; MCP tools stay enabled unless an entry starts with `mcp__`); default = pi's full default toolset. `--pi-thinking <level>` — `off`\|`minimal`\|`low`\|`medium`\|`high`\|`xhigh`\|`max`; on qwen-style vLLM models the level maps to `enable_thinking` (off = off, other = on); default = model default. Thinking text is captured in the task `.md` Reasoning section |
| suites | All 11 admissible: 69 tasks with `--suites full`, 71 with `--suites exhaustive`; 64 by default (`longctx` opt-in). Context gates may reduce these counts. The JavaScript patch task requires Node.js. |
| shared flags effective | `--max-tokens` ✓ when explicit (→ `maxTokens` in the generated `models.json`; otherwise pi's default applies), `--temperature` ✗, `--context-tokens` ✓ (selection gate, incl. pi's own scaffolding, and declared as pi's `contextWindow`) |
| tokens / latency | server `usage` summed over the task's responses; `ttft_model_s` = first assistant event; fastest CLI observed, lowest prompt-token cost |

For pi `tools` tasks, `tools/pi_tools.ts` registers only the task's inert benchmark functions, disables discovered extensions, MCP, skills and context files, and aborts after the first tool-call response. No weather, email, search, booking or stock action is performed. The verifier scores the first assistant response, including invalid calls; the no-call task scores its text. Tool selection does not provide an OS sandbox. `--pi-tools` conflicts with these tasks and causes a task error; omit it or select other suites. Other pi tasks retain normal tool selection. Pi and API requests may differ in provider normalization, sampling and metrics even with the same task definitions. Adding pi to the task allowlist changes the task fingerprints, including for API runs, so comparisons with older runs can warn.

### opencode

Requires OpenCode v2 on PATH. Use an OpenAI-compatible `/v1` endpoint, for example `http://localhost:7679/v1` for llama-server or `http://localhost:4000/v1` for LiteLLM, with the model ID and any required key supplied via `--model` and `--api-key`. Direct native Anthropic access is not implemented; use a compatible proxy route. Existing result directories from earlier versions may contain plaintext keys.

```bash
python3 llmbench.py run --backend opencode --suites smoke
python3 llmbench.py run --backend opencode                     # 48 tasks; backend gates apply
python3 llmbench.py run --backend opencode --suites agentic    # file ops, shell, fixing a failing unit test
```

| item | value |
|---|---|
| invocation | `opencode run --standalone --format json --auto --archived --model llmbench/<model> <prompt>`; large prompts are piped via stdin and system prompts are prepended |
| per-run overlay | `OPENCODE_CONFIG_CONTENT` defines the provider and references the key via an environment variable. llmbench does not write an OpenCode config file. A per-task `XDG_CONFIG_HOME` avoids user-global policies; managed configuration and wrapper scripts may still affect execution. |
| env set | `OPENCODE_CONFIG_CONTENT`, `LLMBENCH_OPENCODE_API_KEY`, `XDG_CONFIG_HOME`, `OPENCODE_CONFIG_PROJECT_DISABLE` |
| backend-specific flags | — (none) |
| suites | 7 (same as dsh/codex/claude) = 48 tasks |
| shared flags effective | `--max-tokens` ✗, `--temperature` ✗, `--context-tokens` ✓ (selection gate only; declared as the model's `limit.context` in the generated config) |
| tokens / latency | server `usage` from accumulated `step_finish` events (`input + cache.read + cache.write` for prompt, `output` for completion); `ttft_model_s` = first `text` event; JSONL stream — tool-use events surface in the task `.md` `CLI events` section |

After any run: artifacts land in the run dir (see the table in Quick start), `report` re-renders, `compare` puts two runs side by side. And the standing rule: backends sharing one endpoint run **sequentially** — never in parallel.

## Metrics (see `metrics_legend` in run.json)

- `ttft_s` — `api`: request sent → first nonempty **content delta**. `cli`: spawn → first stdout byte (includes CLI startup)
- `ttft_model_s` — request/spawn → first **model-originated** output (`api`: earliest reasoning or content token; codex: first item event; claude/pi: first assistant event; opencode: first `text` event; dsh: buffered final message). CLI timings include startup, and differing event granularity limits direct model-latency comparisons
- `ttft_first_reasoning_s` — `api`: request → first reasoning delta (`reasoning` or `reasoning_content`); `pi`: spawn → first nonempty thinking delta, including CLI startup. Other CLI backends leave it unavailable. No thinking event means null, not zero.
- `ttft_first_text_event_s` — API request → first nonempty content delta (the same observation as API `ttft_s`); pi spawn → first nonempty text delta, including startup. Their timing origins differ.
- `content_delta_rate` — API or pi text delta intervals divided by their summed elapsed time, in chunks/s, not tokens/s. It excludes gaps across thinking and tool calls; pi also excludes message and block boundaries. Windows under 250 ms and single-event streams are unavailable. Pi tools tasks use the first assistant response only. API and pi event granularity can differ, so their rates are not directly comparable.
- `gen_tps` — completion tokens / (end − `ttft_model_s`). For `api`, `ttft_model_s` is the earliest reasoning or content token, so the rate includes both reasoning tokens and their generation time; on CLI backends it also spans tool round-trips; suppressed when the window < 1 s (buffered CLIs)
- `decode_tps` — legacy field: API content chunks / (end − first content), in chunks/s, not guaranteed tokens/s (suppressed for windows < 250 ms). Its name is retained for compatibility.
- `overall_tps` — completion tokens / total latency (incl. TTFT)
- `elapsed_s` — run-level suite wall clock, timed monotonically from entering the run (endpoint preflight and task selection included) to the last task completing; `started_at`/`finished_at` bracket only warmup plus the tasks, so the two can differ by the setup time. On its own `report.md` row below the stamps, and in the console summary, as `elapsed: 30m 13s`; a `run.json` without the field falls back to the stamp gap when re-rendered.
- tokens — from server `usage` when the backend reports it (`token_source=server`: codex/claude/pi/opencode — cumulative over the task's internal API calls **including the harness system prompt**; api — the stream's usage chunk). Otherwise prompt and final response are estimated at ~4 chars/token (`token_source=estimate`, e.g. `dsh`, and `api` against engines with no streamed usage). Pi's all-zero normalized usage is treated as unavailable; if any assistant turn lacks usable usage, the task total is estimated rather than presented as a complete server total. `completion_tokens` **includes reasoning tokens**
- **`passed` vs `content_ok`** — two readings of every scored task. `passed` is the strict contract verdict (the answer line must *be* the value). `content_ok` answers a different question: was the value delivered at all, ignoring markdown, quotes, a unit or a prose lead-in — `ANSWER: **408**`, `ANSWER: 408 items`, `ANSWER: A is the knight` all deliver. Answer-shaped verifiers (`exact`, `answer`, `math`, `gridpath`, a tool task's `answer`) and `workflow_decision` split the two. Constraint, unittest, file, patch and post-run verdicts mirror `passed`. Aggregates: `totals.n_content` and `suites.<s>.content/content_rate`; the console summary and `report.md` show `content` only where it exceeds the strict pass count (the `report.md` scorecard always shows the column, so older runs render `—`), `compare` gets a `value delivered` row, and a task `.md` notes when matching content was delivered in the wrong form. The split itself does not relax strict scoring; subsequent verifier corrections can change comparability, so check workload fingerprints and warnings. `content_ok` is a formatting signal, never a correctness claim — `ANSWER: A is the knave` reads as delivered

The `api` backend is the reference for pure server metrics; CLI numbers include harness overhead. **Run backends sequentially when they share one endpoint** (e.g. this host's single vLLM) — parallel runs contend on the NPU and corrupt each other's latency/throughput.

- `resources` — host-wide samples at `--sample-interval`: per-chip utilization, memory used/total, power, and per-sensor CPU/GPU temperatures (`min`/`avg`/`peak` in °C with sample counts), plus system CPU/RAM/page-cache/swap and CLI process-tree CPU/RSS. Missing sensors are `null`/unavailable, never zero; see [Resource sampling](#resource-sampling).
- `telemetry` / `serving_backend` — `host.telemetry` names the detected resource collector (`amdgpu_sysfs`, `nvidia_smi`, `rocm`, `llamagputop`, etc.), with legacy `host.accelerator` kept as a compatibility alias. `config.serving_backend` records the explicit model-server execution backend (`vulkan`, `hip`, `cuda`, etc.) from `-sbe` / `--serving-backend` or `LLMBENCH_SERVING_BACKEND`; it is unset unless supplied and is never inferred from telemetry or the client adapter.

## Resource sampling

By default a background thread samples the local Linux host at `--sample-interval` (default 2 s) during each task. On non-Linux clients these local metrics may be unavailable:

- **Accelerator** (auto-detected, in order):
  1. `amdgpu_sysfs`: native Linux `amdgpu` PCI sysfs/hwmon, keyed by physical PCI BDF (`0000:03:00.0`), not DRM card numbering. Collects GPU busy %, VRAM used/total, memory busy %, per-sensor temperatures (`edge`, `junction`, `mem`), and `power1_average`/`power1_input` when readable. No subprocess, sudo, or ROCm Python binding is needed.
  2. `nvidia`: `nvidia-smi`.
  3. `rocm`: corrected `rocm-smi --showbus --showuse --showmeminfo vram --showtemp --csv` fallback. It parses by header name, understands `cardN` IDs, converts bytes to MiB, maps edge/junction/memory temperatures, and treats `N/A` as null.
  4. `ascend_npu`: `docker exec <container> npu-smi info` (this host: container `qwen3.8`; override with `--npu-container` or `LLMBENCH_NPU_CONTAINER`). Slow (~1.7 s/call), so NPU readings run in their own loop.
- **CPU temperature**: Linux hwmon `k10temp` sensors `Tctl` and `Tccd1` (verified on `lines-ubuntu`), reported separately with no averaging across sensors. Missing CPU drivers/labels report CPU temperature unavailable.
- **System**: CPU %, RAM used/total, page cache (Cached+SReclaimable), swap.
- **Process tree** (CLI backends): CPU % and RSS of the CLI process and all its descendants — attached via `set_root(pid)` right after spawn, so the sample window covers the whole agent run.

GPU snapshots carry their own monotonic timestamp and are not reused as fresh indefinitely: a reading older than `max(5 s, 3 × sample interval)` is marked stale and detached while CPU/RAM sampling continues. Missing accelerator/CPU temperature readings are unavailable, never zero; partial sensor/permission failures keep the fields and devices that did read. Local telemetry failures are recorded as `status` (`ok`/`partial`/`unavailable`/`disabled`), bounded `error`/`warnings`, `gpu_snapshots`, `last_gpu_success_at`, and `cpu_temperature_status` fields in the task `resources` block and standalone `sample` output. Telemetry errors never alter task pass/fail/error verdicts. All `amdgpu` devices are reported separately by BDF, including the integrated GPU; its VRAM aperture and `power1_input` sensor are not part of the discrete inference pool and may overlap CPU/package power domains. Power readings are sensor-domain measurements, not guaranteed whole-board or wall-plug power.

To sample a separate model host, run a [llamagputop HTTP wrapper](https://github.com/XscannedX/llamagputop/pull/1) on that host and select it explicitly with `llmbench run --lgtserver 192.168.1.106:4321 ...` or `llmbench sample -lgts 192.168.1.106:4321`. This is independent of `--endpoint`; the operator must verify the wrapper is on the intended host. Remote selection overrides local container settings and never falls back locally. Failures are nonfatal and reported; stale or duplicate snapshots are discarded. Snapshots are host-wide, may be shared by concurrent tasks, and are not per-request utilization. CPU, RAM, swap and each GPU's utilization, memory and available power are sampled; power may cover only some meters. MiB values are converted to GiB for resource summaries. Remote process-tree and Linux page-cache metrics remain unavailable; wrapper `cached` is reported separately as file cache without reclaimable memory. Remote CPU/GPU temperature values are shown only if the wrapper exposes validated sensor fields; the current wrapper contract does not, so they are marked unavailable rather than inferred locally.

`report.md` renders resources as mean/peak rows, including separate `min`, `avg`, and `peak` temperature rows in °C for every GPU sensor (`edge`, `junction`, `mem`) and every verified CPU sensor (`Tctl`, `Tccd1`) with valid sample counts. Missing sensors show `unavailable` (never `0 °C`). Per-sensor aggregates live under each chip's `temperatures_c` map and at run level under `cpu_temperatures_c`; legacy chip `temp_c` remains an edge-temperature compatibility alias. Per-chip aggregates (avg/min/peak/p50/p95) land in each task's `resources` block. Run-wide remote summaries deduplicate snapshots across tasks; local summaries merge tasks using sample-weighted means and actual minima/peaks. Neither merges task percentiles. Re-rendering older runs uses task-level sample counts where per-metric counts are unavailable, and historic runs without GPU samples continue to report GPU/temperature data unavailable without inventing values. The report host line separates `telemetry:` (the detected collector, also stored in `host.telemetry` and legacy `host.accelerator`) from optional `serving backend:` (`config.serving_backend`); historic runs render `telemetry:` from their stored legacy field. `compare` currently reports latency, throughput, tokens, and scores rather than resource rows.

## Suites

All tasks are original and deterministic (no dataset downloads, no network needed). Select with `--suites` (comma-separated; default = all except `longctx`). `--suites full` includes five longctx tasks, retaining `needle-100k` but excluding all `longctx/needle-100k-*` variants. `--suites exhaustive` is full plus those variants, currently early/late. Explicit `--suites longctx` still selects all seven longctx tasks, and `--tasks` can explicitly request variants, including alongside `full`. Backend and context-budget gates always apply.

| suite | tasks | what's scored | verifier |
|---|---|---|---|
| `smoke` | 3 | pipeline sanity | exact / math / answer |
| `reasoning` | 8 | word problems, knights-&-knaves, syllogisms, sequences, logic fallacies | `ANSWER:` contract + numeric/string equivalence |
| `spatial` | 8 | seeded CLEVR-style 3D table scenes (count/compare/relational), grid shortest path (length + move string), map directions, rotation, cube counting | math / answer / move-string simulation on the grid |
| `ifeval` | 8 | programmatically checkable constraints (exact sentence/word counts, keyword include/exclude, JSON-only shape, line prefixes, casing, punctuation bans, first line) | constraint checkers (all must pass) |
| `coding` | 8 | original unit-tested problems (anagram, roman, intervals, moving avg, parens, flatten, caesar, top-k) | solution read from `scratch/solution.py` if the agent wrote one, else extracted from the first ` ```python ` block; unittest suite run (60 s timeout) |
| `tools` | 8 | OpenAI-style tool calls: correct function, argument subsets, arithmetic expressions safe-eval'd, multi-call, and a "don't over-call" task | tool-call matcher (api and pi) |
| `agentic` | 5 | CLI-only: create a file with exact content, sum a data file, shell-compute, script-and-run word count, fix a failing unit test in a provided repo | file-content / `ANSWER:` math / post-task command re-run (dsh, codex, claude, pi) |
| `mullang` | 8 | prompts in zh / ja / ko / ar / ru / de / es / hi — word problems, a grid path (ru), a 2-sentence constraint (de), a knights-&-knaves (es), exact word count in Devanagari (hi, `script` check) | existing verifiers (math / gridpath / constraints / answer) + script check |
| `longctx` | 7 | opt-in: five retrieval tasks plus numeric synthesis (`sum-32k`) and two-hop lookup (`hops-32k`) with decoys. The existing `needle-8k`, `multi-32k`, and resized `needle-100k` prompts are unchanged by this expansion. `needle-100k-early`, `needle-100k`, and `needle-100k-late` place needles at ~10/50/90% line depth with seeds 304/303/305; this is coverage variation, not an isolated depth experiment. Prompt estimates: ~8.7k / ~34.5k / ~103.2k tokens. All tiers fit the conservative gate for a 128,000/131,072-token window plus pi scaffolding and an explicit 16,384-token output reservation; the heaviest needs ~122.8k estimated tokens. Actual counts depend on the tokenizer; unset output budgets guarantee no headroom | `ANSWER:` exact/ordered or numeric (api + pi; large pi prompts use stdin) |
| `workflow_decision` | 6 | benchmark evidence, diagnosis, review, tool recovery, context and release decisions | strict JSON object plus content/format diagnostics (api and pi) |
| `workflow_patch` | 2 | repair a JavaScript adapter or Python config migration by editing only the designated file | withheld behavior checks and workspace scope checks (pi only) |

Test scripts live in `tests/`. From the repository root, `python3 -m tests.selftest` runs fast offline checks: the verifier self-tests plus characterization probes for the CLI backends (argv/env/overlay), the api streaming parser and the strict/content verdict split (no model, no network). `python3 -m unittest discover -s tests -v` runs the scoring, streaming, CLI lifecycle, resource, workload-identity, repeat-statistics, long-context, and workflow regressions.

Coding, agentic, and workflow patch tasks execute generated code or shell commands as the local user. Use an isolated disposable host. Embedded test suites require a successful exit, the expected nonzero test count, an out-of-band runner summary, and unchanged protected test files before and after execution. These are integrity checks, not a security sandbox. JSON-only tasks reject fences/prose and validate integer and list-item types; tool tasks validate required argument types and requested values. Corrected scores for these tasks are not directly comparable to older scores.

### Short workflows

Run the decision and repair suites separately to apply the recommended run-level budgets. Set `LLMBENCH_ENDPOINT` and `LLMBENCH_MODEL` or pass `--endpoint` and `--model` as usual.

```bash
python3 llmbench.py run --backend api --suites workflow_decision \
  --max-tokens 4096 --timeout 120 --retries 0 --concurrency 1
python3 llmbench.py run --backend pi --suites workflow_patch \
  --max-tokens 8192 --timeout 300 --retries 0 --concurrency 1 \
  --pi-tools read,edit,write,bash
```

The decision tasks use only evidence in their prompts; simulated tool and release records do not exercise real services or installed releases. Strict pass requires one JSON-only reply with the expected keys and values. In `run.json` and task verdicts, `format_ok` indicates that the full reply parses as strict JSON, while `content_ok` can also credit one matching object wrapped in prose or fences.

Patch tasks seed a fresh scratch directory with the implementation and visible test. The visible test must stay unchanged; the grader checks workspace scope before and after running the withheld tests. It scores the edit even without a final reply. A verifier runtime fault such as missing Node is reported as a failed patch verdict with an evaluation error in its detail; model transport errors remain run errors. Use a disposable host. Keep Pi versions, tools, thinking, and discovered configuration consistent, and run without auxiliary extensions, skills or models that could provide extra assistance. Pi's token cap is per model response, not per whole tool session.

The new suites participate in default, `full` and `exhaustive` runs wherever supported. Compare only matching task selections, settings and budgets. Task IDs use unnumbered names such as `workflow_decision/benchmark-audit` and `workflow_patch/config-migration`. Use the new IDs with `--tasks`. Saved runs using the former numbered IDs are unchanged, and `compare` reports them as different tasks. Native workflow fingerprints cover prompts, setup, answer keys and the bundled evaluator; they also differ from legacy adapter fingerprints. A few repetitions can show fixture-level stability, not general model superiority.

### What each suite actually scores

`tools/search` explicitly requests a web search for the latest stable Python release. It scores the first `search_web` call and argument schema, not query relevance or a search result; no real search runs. The prompt change in 0.4.1 changes the task fingerprint, so comparisons with earlier runs warn.

Of the 71 tasks, 51 decide on the **reply text** and 20 on **behavior** — which is why decoding temperature moves a pass rate at all (counts come from the verifier types, not from the suite names):

| verdict class | tasks | where | breaks when the model |
|---|---|---|---|
| value on the `ANSWER:` line (14 `answer` + 18 `math`) | 32 | smoke, reasoning, spatial, agentic, mullang, longctx | decorates or explains it → strict fail, `content_ok` pass |
| move string (`gridpath`) | 2 | spatial (`grid-path`), mullang (`ru-grid`) | writes `up, up, right` instead of `UURR` |
| whole-reply form (10 `constraints` + 1 `exact`) | 11 | ifeval (8), mullang (`de-constraints`, `hi-words`), `smoke/pong` | adds any prose: word/sentence/line counts, casing, banned chars, first line, JSON shape and the single-word reply all read the **entire** reply |
| strict JSON object (`workflow_json`) | 6 | workflow_decision | adds prose or fences, supplies wrong values, or changes the required key set |
| workspace behavior (8 `code` + 1 `file` + 1 `run` + 2 `workflow_patch`) | 12 | coding (8), agentic (`file-create`, `fix-bug`), workflow_patch | nothing — phrasing is irrelevant, only what the code/file does |
| tool-call contract (`toolcall`) | 8 | tools | nothing textual — call name/args must match (a string arg is exact modulo case, so `Tokyo` ok, `Tokyo, Japan` not); `tools/no-call-needed` checks the answer line too |

Practical consequence: **greedy (`--temperature 0`) measures reasoning plus terse formatting; endpoint-default sampling measures reasoning plus willingness to obey a format contract under verbosity.** Both are real capability, so nothing is dropped — read the two numbers apart (`passed` vs `content`), and use `--repeat N` when you want adherence as a rate instead of a single coin flip.

## Run modes

- **Preflight** — before the first task, every `run` does a best-effort `GET <endpoint>/models`: a dead endpoint or an unlisted model surfaces as one warning line instead of N retried task errors. It never blocks the run (an engine may not implement `/models`, or may serve the model under an alias the list does not show).
- `--retries N` (default 1) — re-attempt a task that **errors** (transport/ crash), not one that merely fails its verifier (a fail is a real verdict). A deterministic client-side rejection (HTTP 4xx other than 408/425/429 — context too long, unsupported parameter) is **not** retried: replaying the same body only costs another round trip. Each task records its `attempts` and its `retryable` flag; the scratch dir is wiped between attempts so a crashed run's half-written `solution.py` can't leak into a retry.
- **Context gating** — with `--context-tokens N` declared, tasks that carry a prompt footprint (`longctx` tiers, see `list`) plus any explicit `--max-tokens` reservation that cannot fit inside N are skipped up front, one logged line per task spelling out its own arithmetic (`prompt est + pi scaffold est + --max-tokens = need, > N declared, short by M`), and recorded the same way in `run.json` as `config.context_skipped`. With `--max-tokens` unset, the gate reserves zero output tokens and checks only prompt plus scaffolding; it cannot guarantee room for the backend/server's output budget. No engine-specific probing, no error string parsing: the harness never guesses a server's window. The estimate divides chars by **3.8 with a 2 % margin**, calibrated on the reference deployment (served 3.79–3.82 chars/token) — tokenizers that pack this filler denser (gpt-oss-20b measured **4.4–4.7**, i.e. the estimate runs 21–26 % high there) can therefore be screened out while they would actually fit. The gate is a pessimist on purpose: leave it at `0` to send everything, lower `--max-tokens`, or declare the window you really serve.
- **Transport/process integrity** — an API stream must reach `[DONE]` or a finish reason before EOF; `[DONE]` ends reading immediately. Premature EOF is a retryable transport error. A nonzero CLI exit is an error even if partial answer text exists, and large stdin writes share the task deadline.
- **No silent verdicts** — a response with no content and no tool call is scored, never passed by default: reasoning but no answer (`finish_reason= length`) is a `fail` with `truncated: true` and a hint to raise `--max-tokens`; a completely empty response is an `error`. Tasks whose verifier reads the workspace (`file`, `run`, `code`) are still scored when the agent said nothing but did the work.
- `--concurrency N` (default 1) — run N tasks in flight (load mode). Each task keeps its own resource sampler, so per-task NPU/CPU samples stay attributed; the shared endpoint is the thing under load.
- `--repeat N` — repeat every task N times. For each metric, a CI requires at least two complete repeats with the same task IDs, no task errors, and no missing metric values or duplicate task/repeat rows. Compute one mean per repeat, then a Student-t 95% half-width across those means (`totals.ci95_method=repeat-means-student-t`, `*_ci95`; `±` in summaries, reports, and comparisons). Degrees of freedom are conservatively capped at 30. The approximation assumes independent, approximately normal repeat means and measures fixed-workload repeatability, not accuracy uncertainty or variation between tasks. Missing intervals are `null`, including every single-repeat run. Legacy pooled-task intervals are not displayed as repeatability estimates; historical files remain unchanged.

## Notes / host facts

- **Host and backend labels (0.6.0):** `host.telemetry` records the detected resource collector and `host.accelerator` remains a legacy compatibility alias; the report host line prints `telemetry: <source>`. `config.serving_backend` is an optional explicit model-server backend supplied with `-sbe NAME` / `--serving-backend NAME` or `$LLMBENCH_SERVING_BACKEND` (flag wins), normalized to a short lowercase token such as `vulkan`, `hip`, `cuda`, `metal`, or `cpu`. It is absent by default, never inferred, shown as `serving backend: NAME` only when set, and differences between two explicitly set values trigger a `compare` warning. Historic runs without the field still render and do not trigger that warning.

- **Defaults (0.2.0):** `--temperature` is unset by default, so the api backend omits the parameter and the endpoint's own sampling config is what gets measured; the recorded pre-0.2.0 baselines in `results/` were all greedy (`temperature: 0.0` in their `run.json`). Re-run with `--temperature 0` for a directly comparable number, or treat the recorded `temperature` field as the split. Same release: `longctx/needle-128k` was resized (512k → 448k filler chars) so it fits a 128k-token window.
- **Real-endpoint confirmation (2026-10-16, `results/local/20261016-233946_gpt-oss-20b_pi`):** 51/51 pass, 0 errors, every task one attempt, `temperature` omitted — served prompt tokens 7 364 / 27 894 / 95 847 for the three `longctx` tiers, so the resized heavy tier cost 95 847 prompt + 16 384 requested output = 112 231 tokens on that deployment (at that same measured density, the old 512k-char prompt would have cost ≈110k prompt tokens there — and 134 227 on the Qwen3.8 deployment, which is where the resize was actually needed)
- **Strict vs content (0.2.0):** measured across the recorded baselines and the two endpoint-sampled local runs — all 28 ANSWER-line tasks score a *correct* answer wrong when it is decorated or explained (`ANSWER: **408**`, `408 items`, `The answer is 408.`, `A is the knight`); `--temperature 0` hid this because greedy reliably emits the bare token. Observed for real: `reasoning/knights-knaves` in a qwen3.6-35b-a3b pi run (`exp=A got='A is the knight'`). All strict tasks are **kept** — contract adherence is capability, and `ifeval` measures nothing if its constraints are relaxed — and the verdict is split instead: each of the 30 answer-shaped tasks (28 ANSWER-line + 2 move strings) reports `content_ok` for those variants while `passed` stays strict; the 8 `toolcall` tasks mirror the call contract, which *is* the behaviour. Re-scoring 275 recorded verdicts with the new verifiers changes **zero** strict outcomes. `smoke/pong` is the one intentional strict change: trailing punctuation now passes (`pong.` ok, `The word is pong` still fails, and reads as delivered).
- **Two recorded non-sampling failures, for the record:** `ifeval/first-line-number` failed 4 runs because the reply said "The **42nd** Street" — the word-boundary check for `42` correctly rejects it, but the prompt's "contain the number 42" invites that phrasing; and `agentic/file-create` / `agentic/fix-bug` failed on claude at temp 0 with "write permission hasn't been granted yet" — CLI permission gating, not the model.
- Local model: `qwen3.8` = Qwen3.8-27B-w8a8 (W8A8, 262k ctx, MTP spec-decode) served by vLLM 0.23.0 on `0.0.0.0:8000` inside host-networked container `qwen3.8` (8× Ascend 910B4 NPUs, 64 GB HBM each).
- Host `npu-smi` is broken; NPU state is read via `docker exec qwen3.8 npu-smi info`.
- Live validation (all against `qwen3.8`): `api` full 43-task run = 43/43 pass (gen ~88 tok/s, TTFT p50 2.5 s); `dsh` 39/40 (one genuine model miss); `codex` agentic 5/5 (including fixing a failing unit test); `claude` smoke 3/3 + agentic 5/5 — all CLIs fixed `buggy.py` and created exact-content files. vLLM 0.23.0 serves Anthropic `/v1/messages` natively (no bridge).
- **Definitive 4-backend baseline (2026-10-13, runs 20261013-1718…1742, sequential on the shared endpoint):** 163/163 task-runs passed (api 43 + dsh 40 + codex 40 + claude 40). Standout numbers: api TTFT avg 4.7 s / gen 84 tok/s (content decode 27 tok/s); dsh is buffered (TTFT ≈ total, ~12 s) with no token usage (estimated); codex has the lowest TTFT (0.36 s — events stream early) but a ~16 s per-task overhead; claude ~12 s per task. Prompt-token cost of the CLI harnesses dwarfs the prompt itself (codex ~593k, claude ~1.16M across 40 tasks vs api 7.8k) — expected, and visible in the `compare` table.
- **pi backend added (2026-10-14, run 20261014-074156, same host/endpoint):** 48/48 task-runs (the 40 shared tasks + 8 `mullang` tasks, which postdate the other CLIs' baselines and are pi-only there) → 211/211 total across the five backends. pi is the fastest CLI backend (total avg 7.3 s vs claude 11.6 / dsh 11.8 / codex 16.9 s) and the most token-efficient (279k prompt tokens vs codex 593k / claude 1.16M; dsh 2.9k estimated) — see `results/pi-compare.md`.
- **dsh true-cost measurement (2026-10-14, run `20261014-160020_qwen3.8_dsh`):** loopback usage-logging proxy (`tools/usage_proxy.py`, injects `stream_options.include_usage`) captured 129 dsh internal calls — **752.9k prompt / 25.7k completion tokens over 48 tasks** (~15.7k prompt/task: a ~170-token session-title call echoing the task prompt + ≥1 agent call carrying ~8.9k of dsh scaffolding). The harness's visible-text estimate (8.6k) understated it ~91×. Verdicts identical to the raw run (47/48; `ifeval/first-line-number` miss reproduced in all three dsh runs at temperature 0).
- The DSH file sandbox denies writes to `~/.dsh` and `~/.codex/tmp`; the CLI backends therefore need a one-shot `danger-full-access` escalation in this harness (on a normal shell they just run).
