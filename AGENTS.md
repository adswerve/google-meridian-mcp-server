# AGENTS

FastMCP server exposing Google Meridian MMM analysis and budget optimization to agents.
Transport stays thin; orchestration lives in `services/`, Meridian compute in `meridian/`
(inside worker processes), and storage/caching in `persistence/`.

## Coding Guidelines

Bias toward caution, clarity, and the smallest complete change.

### 1. Think Before Coding
- State assumptions explicitly; if multiple interpretations exist or something is unclear,
  present options and ask instead of guessing silently.
- Before editing, map every place the change must reach (callers, tests, fixtures, config,
  exports) and what it could break for users. That is scope; extra features are not.
- If a simpler approach exists or a requirement is unjustified, say so before building.

### 2. Smallest Complete Change (Simplicity First)
Pick the first option that fully solves the task:
1. **Skip it** if nobody asked for the feature, option, or flexibility.
2. **Reuse existing codebase** helpers, services, or patterns the way surrounding code does.
3. **Use stdlib / platform / installed dependencies** — never add a dependency for a few lines.
4. **Write the minimum clear code** (a cryptic one-liner is not short; deletion beats addition).

- No speculative abstractions, wrappers, config knobs, or error handling for impossible cases.
- Be lazy about the solution, never about the change: update every caller, test, and fixture
  your edit touches. Keep existing error handling and validation when moving or merging code.
- **Bug fixes:** grep every caller of the touched function first, then fix the root cause once.
- **Never cut:** validation at trust boundaries, security, data-loss protection, or anything
  explicitly requested.
- Comment only the *why* code cannot show (one line). Mark deliberate shortcuts with
  `shortcut: <limit>, <when to upgrade>`.

### 3. Surgical Changes
- Every changed line must trace directly to the request. Match existing style; do not
  refactor, reformat, or "improve" unrelated adjacent code.
- Remove imports, variables, or functions made unused by *your* change; mention pre-existing
  dead code instead of deleting it.

### 4. Goal-Driven Verification
- Turn each task into a verifiable check (write a failing test or assertion first, then make
  it pass) and loop until `uv run pytest` and `uv run ruff check src scripts tests` are green.
- **Tests must fail when their rule is reverted:** assert the specific value, window, or
  channel — never just that "a result came back".
- End non-trivial replies with what you skipped or did not check, and any residual risk.

## Architecture & Layer Boundaries

`server.py` (FastMCP + lifespan) → `config.py` (`RuntimeConfig`) → `bootstrap.py`
(persistence, `DiscoveryCache`, `ResultCache`, optimization registry/executor, queue poller)
→ `transport/tools.py` → `services/` → `execution/` (`WarmWorkerPool` for analysis;
`AsyncSubprocessExecutor` warm local pool or `CloudRunJobExecutor` for optimization)
→ worker (`execution/worker.py` / `analysis_ops.py`) → `meridian/`.

| Put this | Here |
| --- | --- |
| Agent-facing tool contracts | `transport/tools.py` |
| Orchestration & response shaping | `services/` |
| Validation, errors, reusable types | `domain/` (no `importlib.metadata`, no Meridian) |
| Meridian adapters & compute engines | `meridian/` (`LoadedModel`, `*Engine`, facades) |
| Backend access, caching, run registry | `persistence/` |
| Worker pools, subprocesses, Cloud Run, routing | `execution/` |

- **Import boundary (`ruff` `TID251`):** `meridian`, `tensorflow`, `tensorflow_probability`,
  `jax`, and `google_meridian_mcp_server.meridian` are banned outside `meridian/`,
  `execution/worker.py`, `execution/analysis_ops.py`, `tests/`, and `scripts/`.
- **Payload discipline:** keep tool responses JSON-safe, deterministically ordered (explicitly
  sort whenever order is not inherently meaningful), and free of broad exception swallowing.
- **Shared metadata & tests:** reuse `LoadedModel` / `ModelMetadataInspector` /
  `MeridianInterrogator`. Use xarray/pandas fakes for unit tests, mocks at GCS/FastMCP/Meridian
  boundaries, and test at least one happy path and one error path per new analysis branch.
- **Terraform (`.tf`):** check current syntax via context7 (`/hashicorp/terraform-provider-google`).
- Never couple runtime code to `references/` or `specs/`.

## Environment, Engine & Model Format

- **Stack:** Python `>=3.13,<3.14`; `google-meridian[schema,geox]>=2.3.0,<2.4`;
  `fastmcp>=4,<5`; `ruff` `target-version = "py313"`; BSD-3-Clause license.
- **`uv.lock`** is tracked for dev and CI only — all three Dockerfiles run `pip install "."`.
- **`<2.4` cap:** the vendored full-funnel analyzer uses Meridian private internals; widen only
  after re-vendoring and re-running the full-funnel gates.
- **Engine (JAX + float64 everywhere):** `MERIDIAN_BACKEND = "jax"` is a module constant in
  `execution/base_subprocess.py` (no per-tier engine setting). `child_env` applies thread
  defaults with `setdefault` but overrides `TF_CPP_MIN_LOG_LEVEL`, `MERIDIAN_BACKEND`, and
  `MERIDIAN_ENABLE_JAX_X64="true"` unconditionally before `env_base`/`extra`.
  `CloudRunJobExecutor` re-injects both Meridian vars as container overrides.
- **Format:** `.binpb` only. `.pkl` is removed (`UnsupportedModelFormatError`; see
  `reports/pkl-format-removed.md`).

## Full-Funnel Models

`<exp>/model.binpb` + `<exp>/mediators/<organic_channel>.binpb` is one model (`model_id = <exp>`).
Every tool serves full-funnel results; only `get_funnel_breakdown` exposes stage-1 mediators.

- **Modules:** `meridian/full_funnel/{analyzer,validation,loading,decomposition,visualizers}.py`.
  `group_model_files` (`persistence/base.py`) groups mediator files (skipping orphans with a
  warning) and hashes all stage etags into `model_version` for cache keys and opt fingerprints.
- **Decomposition:** `indirect(c) = FF(c) − D(c)`; per mediator `I_{c,m} = FF_m(c) − D(c)`,
  `built_m = Σ_c I_{c,m}`, `rest_m = O_m − built_m` (mediator saturation `"none"`). Relabelling
  assigns `rest_m` and adjusts `All Channels` to `All − Σ built_m` so rows + baseline = expected
  outcome. Never clamp negative `rest_m`. Derived values are posterior means only (median/CI/prior
  are null). Both `baseline_summary_metrics` and `get_model_fit` subtract `Σ rest_m`.
- **Vendored `analyzer.py`:** never edit directly (hash-pinned by test, excluded by ruff).
  Re-vendor with `scripts/vendor_full_funnel_analyzer.py`.
- **Optimization & limits:** maximizes total effect; direct/indirect split is scored post hoc
  via `optimizer_facade`. Future runs require the whole future window. KPI-with-RF +
  mediator-without-RF crashes inside upstream `_map_new_data_to_mediator` (`missing_model_data`).
  Result-cache hits check `model_version` via discovery (2 h TTL).

## Commands & Verification Gates

```bash
uv run python -m google_meridian_mcp_server.server
uv run pytest
uv run ruff check src scripts tests            # format: uv run ruff format src scripts tests
uv run python -m scripts.validation.live_validate   # --force rebuilds gitignored fixtures
```

- **`live_validate`:** in-process acceptance gate (178 matrix assertions + local cloud gate
  `3/3`). First run builds tiny MCMC fixtures under `models/_validation/`. **Never run two
  instances concurrently** — startup `rmtree`s shared run/fixture paths.
- **Deployed server:** `scripts/validation/remote_smoke.py --url ...` tests HTTP against Cloud
  Run (set `MCP_AUTH_TOKEN` when auth is enforced). Always pass `--force-rerun` when smoking a
  second tier, and corroborate against `gcloud run jobs executions list`.
- **Drift harness:** `scripts/validation/capture_baseline.py` and `diff_baseline.py`.
  **HAZARD:** never `--force` or recapture `v1.7-engine` (Meridian 1.7 is uninstalled).
- **Evidence:** committed verification reports live under `reports/` (start at `reports/README.md`,
  including `reports/verification-gaps.md`).

## Known Issues & Deployment Gotchas

- **`config_fingerprint` excludes `compute_tier`:** identical `(model_id, config, meridian_version)`
  silently reuses an existing run on another tier (`reused=true`); pass `force_rerun=true`.
- **Unfiltered `get_training_data`:** multi-MB payload (context-budget issue). `json_response=True`
  avoids the Python SSE event-size cap, trading it for Cloud Run's 32 MiB non-streaming limit.
- **Warm pools & concurrency:** `WarmWorkerPool` bounds in-process analysis workers
  (`ANALYSIS_POOL_SIZE`, default 2) with LRU model caching (`WORKER_MAX_LOADED_MODELS=3`) and
  call/RSS recycling. `OPTIMIZATION_MAX_PARALLEL` is per instance and counts unreaped launches.
- **Durable queue & reconciliation:** the lifespan poller (`OPTIMIZATION_POLL_INTERVAL_SECONDS=30`)
  only ticks on a live instance with CPU (`cloud_run_service.tf` defaults to scale-to-zero and
  request-only CPU). Startup `reconcile_orphans` is best-effort/unretried and costs ~9 GCS RPCs
  per run in the bucket (cold-start risk past ~1,000 runs). `cancel_optimization` has best-effort
  windows where a failed `cancel_execution` RPC or stale-heartbeat pop can leave a job billing.
- **Terraform (`deploy/terraform/`):** undeclared vars in `terraform.tfvars` warn silently —
  verify against `variables.tf`. Projects whose org policy blocks `allUsers` fail that one IAM
  binding and require `MCP_AUTH_TOKEN=$(gcloud auth print-identity-token)`.
