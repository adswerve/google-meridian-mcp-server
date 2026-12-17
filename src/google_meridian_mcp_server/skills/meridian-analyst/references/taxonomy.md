# Model taxonomy

Four facts describe every Meridian model on this server: two independent axes
(geographic scope and revenue capability) plus two structural features — whether
it is **full-funnel** (see `full-funnel.md`) and whether it has **time-varying
media effects** (`has_changepoints: true`, mutually exclusive with full-funnel).
Read them off `get_model_overview` before choosing tools or metrics.

## Axis 1 — geographic scope

| Type | What it is | Consequence |
| --- | --- | --- |
| **National** | One aggregated series for the whole market. | No geo dimension; geo filtering and per-geo optimization do not apply. |
| **Geo** | Per-region series (e.g. `US-CA`, `US-NY`) with populations. | You can slice, report, or optimize over a subset of regions, or aggregate across them. |

## Axis 2 — outcome / revenue capability

This axis decides which metrics are legal.

| Type | Revenue-capable? | Native objective | `outcome_mode` |
| --- | --- | --- | --- |
| **Revenue** | Yes | ROAS/ROI | `revenue` |
| **KPI + `revenue_per_kpi`** | Yes — KPI × revenue-per-KPI becomes revenue | ROAS/ROI | `revenue` |
| **KPI-only** | No | CPIK | `kpi` |

"Revenue-capable" means the model can express the outcome in revenue terms.
KPI-only models can only express cost per incremental KPI.

## Metric / tool validity matrix

| Metric or tool | Revenue | KPI + revenue_per_kpi | KPI-only |
| --- | --- | --- | --- |
| `roi`, `marginal_roi` | valid | valid | `metric_not_supported` |
| `cpik`, `marginal_cpik` | valid | valid | valid |
| `roi_over_time` | changepoints only | changepoints only | `metric_not_supported` |
| `cpik_over_time` | changepoints only | changepoints only | changepoints only |
| `get_reach_frequency` | RF channels only | RF channels only | RF channels only |
| `get_funnel_breakdown` | full-funnel models only | full-funnel models only | full-funnel models only |
| every other analysis tool | valid | valid | valid |

- `roi`/`marginal_roi` require revenue; on a KPI-only model they raise
  `metric_not_supported`.
- `cpik`/`marginal_cpik` are defined for every model — always a safe efficiency
  metric to fall back on.
- `roi_over_time` requires **both** changepoints (`has_changepoints: true`) and
  revenue capability; `cpik_over_time` requires changepoints and works on any
  outcome type. Calling either on a static model raises `metric_not_supported`.
  Changepoints and full-funnel models are mutually exclusive.
- `get_reach_frequency` is gated on model *structure* (must have reach/frequency
  channels), independent of the revenue axis; on a non-RF model it is not offered
  and raises `metric_not_supported`.

## Read validity at runtime — do not guess

`get_model_overview.available_tool_options` is computed from the loaded model, so
it already reflects both axes:

- It **omits** `roi`/`marginal_roi` for no-revenue models.
- It **lists** `roi_over_time` only when `has_changepoints` is true and the model
  is revenue-capable, and `cpik_over_time` only when `has_changepoints` is true.
- It **lists** `get_reach_frequency` only when the model has RF channels.
- It **lists** `get_funnel_breakdown` only on full-funnel models.
- Under `run_optimization`, it enumerates the legal channels and geos and reports
  `has_changepoints` (plus `changepoint_channels` and `changepoint_effects` when
  changepoints are present).

Rule: if a tool or metric is not in `available_tool_options`, do not call it. The
overview is authoritative over any assumption from this document.

## Optimization objective follows the same axis

`run_optimization` picks its objective from the same revenue capability: revenue
models optimize ROAS, KPI-only models optimize CPIK. A `target_roas`/`target_mroas`
`target_value` given against a KPI objective (including a KPI-only model with `use_kpi`
omitted) is a cost per extra conversion, inverted by the service, not a ROAS. Normally
let the model's native objective apply; override only with a clear reason. On a
full-funnel model the objective is the total (direct + indirect) effect. Full
workflow: `budget-optimization.md`.

## Future optimization: two independent axes of input

`run_future_optimization` splits its inputs into two axes that move
independently — knowing which axis a business statement belongs to is what lets
you translate it into the right field.

| Axis | Covers | Set by |
| --- | --- | --- |
| **Allocation axis** | The budget total and the spend mix you intend to run | `scenario` (same as `run_optimization`) + `planned_allocation` |
| **Cost-structure axis** | Cost-per-media-unit, flighting, and revenue-per-KPI — always carried forward from a historical window, never entered directly | `future.reference`, optionally scaled by `future.cost_multipliers` / `future.revenue_per_kpi_multiplier` |

A statement like "we plan to spend $2M, weighted toward search" is an
**allocation-axis** input (`scenario.budget` + `planned_allocation`). A statement
like "TV is getting 15% more expensive" or "plan like last year's holiday season"
is a **cost-structure-axis** input (`cost_multipliers` or `reference`
respectively) — there is no way to set cost-per-media-unit or flighting directly;
they only ever come from the chosen `reference` window. See `glossary.md`
("reference window", "cost multiplier", "flighting", "planned allocation") for
term definitions and `budget-optimization.md` for the full field reference.
