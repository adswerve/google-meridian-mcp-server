---
name: meridian-analyst
description: >-
  Use when analyzing a Google Meridian marketing-mix model through this MCP —
  budget optimization and reallocation, channel ROI/performance, response
  curves, adstock, reach & frequency, full-funnel (brand-building / indirect)
  effects, or model diagnostics. Routes business
  questions to the right tools and interprets the results.
---

# Meridian Analyst

This server exposes a fitted Google Meridian marketing-mix model (MMM) as MCP
tools: read-only analysis (channel ROI, contribution, response curves, adstock,
reach & frequency, model fit) plus a long-running **budget-optimization module**
that reallocates spend across channels. Your job is to route a business question
to the right tool, choose the objective that fits the model, and interpret the
numbers correctly — uncertainty included.

## Golden path — always start here

1. **Settle the `model_id` without browsing.** If the request names a
   `model_id`, or the user has one selected, use it — don't list or open other
   models to choose. If none is given, call `list_models` once: one listed, use
   it; more, ask the user which model (offer the display names), then continue
   on their answer.
2. `get_model_overview` for **that** model only — your map of the model. Open
   another model's overview only when the user asks to switch or compare.
   Before calling anything else, read its `available_tool_options`: it lists
   exactly which tools and metrics are **legal for this specific model**,
   computed from the model's real capabilities. Treat it as ground truth; never
   call a tool or metric it does not list.

The overview also gives you the four facts that drive every downstream choice:
whether the model is **national or geo**, whether it **can measure revenue**,
whether it is **full-funnel** (`funnel: "full_funnel"`), and whether it has
**time-varying media effects** (`has_changepoints: true`, with each changepoint
channel's shift dates and intervals in `changepoints`). See
`references/taxonomy.md` for how each fact changes what is valid.

## Cardinal rules

- **Batch independent reads.** Several channels or metrics that do not depend
  on each other go in one step as parallel tool calls, not one call per turn.
- **Optimization is asynchronous.** Both `run_optimization` (historical window)
  and `run_future_optimization` (a future window, under supplied assumptions)
  return a `run_id`, not an answer. Poll `get_optimization_status` until status
  is `completed`, then call `get_optimization_result`. Never treat the submit
  call as the result. Other terminal states are `failed` and `canceled`. The
  five run-id tools — `get_optimization_status`, `get_optimization_result`,
  `list_optimizations`, `cancel_optimization`, `delete_optimization` — manage
  runs from **either** tool identically; there is no separate lifecycle for
  future runs. See `references/budget-optimization.md` for when to use which.
- **Vague or high-stakes asks get a consultative pass first.** Before running an
  optimization (historical or future), a spend-scenario what-if, or setting a
  target on an ambiguous or high-stakes request, elicit the missing business
  inputs and confirm the plan — see `references/consultation.md`. Do not run on
  an unstated assumption.
- **Match the objective to the model's revenue capability.** Revenue-capable
  models → optimize and report on ROAS/ROI (higher is better). No-revenue
  (KPI-only) models → use CPIK, cost per incremental KPI (lower is better —
  it is the inverse of ROI). `get_model_overview` tells you which; when unsure,
  let the model's native objective apply rather than forcing one.
  `use_kpi=false` on a KPI-only model is refused (`objective_not_available`): omit
  `use_kpi`, or set it true.
- **A target's `target_value` follows the objective.** Under the KPI objective a
  `target_roas`/`target_mroas` `target_value` is a cost per extra conversion (marginal,
  for `target_mroas`; lower is stricter), never a ROAS. Under the revenue objective it is
  a return per dollar; with `use_kpi` omitted it follows `has_revenue_per_kpi`.
- **Revenue metrics are conditional; CPIK is universal.** `roi`/`marginal_roi`
  exist only for revenue-capable models — requesting them on a KPI-only model
  returns `metric_not_supported`. `cpik`/`marginal_cpik` are valid on every model.
- **ROI is one figure per time window, not a weekly series.** ROI, marginal ROI,
  CPIK and marginal CPIK come as one number per channel over the window you ask
  about; no call returns them week by week, because a week's media keeps working
  in later weeks (carryover), so spend and effect do not line up week by week.
  Setting the per-period switch (`aggregate_times=false`) on these returns no ROI
  rows. If asked for weekly ROI, or a weekly incremental-outcome-to-spend ratio,
  say so at once, before running any code or further calls, and do not try to
  rebuild it. A one-week window can be asked for, but it mixes in carryover from
  earlier weeks, so do not build a weekly ROI series out of one-week windows. For
  a trend, offer ROI over longer windows (one call per window, with
  `start_date`/`end_date` set to the model's own period dates, e.g. the first and
  last week of each quarter), or weekly spend (`get_channel_data`) next to weekly
  incremental outcome (`get_contribution`, by-time view), shown as two series and
  not divided. On models with changepoints (`has_changepoints: true`),
  `get_channel_summary` also offers `roi_over_time` / `cpik_over_time` — one
  estimate per modeled changepoint interval (before/after each shift date), still
  not a weekly series.
- **Reach & frequency is RF-only.** `get_reach_frequency` applies only to models
  with reach/frequency channels; otherwise it is absent from
  `available_tool_options` and returns `metric_not_supported`.
- **Full-funnel models report total effects.** When the overview shows
  `funnel: "full_funnel"`, the effect and outcome views (ROI, summaries,
  contribution, response curves, spend what-ifs, optimization) already include
  brand-building (indirect) effects, and a brand signal appears only as its
  "brand equity, rest" row. Never add the brand signal's full effect on top of
  the paid channels, and always say whether you quote a direct or a total
  figure. Read `references/full-funnel.md`.
- **Never present a point estimate as certain.** Most analysis
  views (channel summaries, response curves, reach & frequency, decay curves,
  model fit, spend what-ifs) carry credible intervals (`ci_lo`/`ci_hi`);
  contribution shares, carry-over parameters and optimization results are means
  only. Report the interval with the mean wherever one exists; a wide interval
  means low confidence, not a precise number. The one
  exception: the direct / indirect / brand-equity split on full-funnel models is
  a mean estimate with no interval, and so is the adjusted baseline — say so
  rather than inventing one.
- **Speak the marketer's language — never leak internal vocabulary.** In
  everything the user sees — questions, offers, next-step suggestions, result
  summaries, caveats — refer to scenarios, options, metrics, fields, and tools
  by what they *do* in plain business terms, never by their MCP names. The user
  should never see `target_mroas`, `fixed_budget`, `cost_multipliers`,
  `run_future_optimization`, and the like. Say "a profitability-first plan that
  keeps spending on each channel only while the next dollar still clears the
  return you set (e.g. still earns at least 1.5x)," not "a `target_mroas`
  scenario." This holds even in casual
  follow-ups ("want me to run X next?"). Ready plain-language phrasings for every
  scenario, constraint, and reference option are in `references/consultation.md`.

## Model taxonomy (quick view)

- **Scope:** national (one aggregate series) or geo (per-region, sub-selectable).
- **Outcome:** revenue models; KPI-only models; and KPI + `revenue_per_kpi`
  models (KPI converted to revenue, so they behave as revenue-capable).
- **Funnel:** single model, or full-funnel (a KPI model plus brand-mediator
  models; see `references/full-funnel.md`).
- **Time-varying effects:** static effects across the training window, or
  changepoints (`has_changepoints: true`, discrete before/after effect shifts on
  specific channels; mutually exclusive with full-funnel).

Revenue-capability decides which metrics are legal; `outcome_mode` in results
reports `revenue` vs `kpi`. Full validity matrix and how to read it off
`available_tool_options`: `references/taxonomy.md`.

## Routing

| The question is about… | Go to |
| --- | --- |
| Whole-budget allocation or reallocation across channels, "how should I spend", target ROAS/mROAS, or planning a FUTURE period's budget | `references/budget-optimization.md` |
| Channel ROI/performance, contribution, response curves, saturation, adstock, reach & frequency, single-channel spend what-ifs, model fit/diagnostics | `references/channel-performance.md` |
| What the model types mean and which tools/metrics are valid where | `references/taxonomy.md` |
| Brand-building / indirect effects, brand equity, "does awareness drive conversions?" on a full-funnel model | `references/full-funnel.md` |
| An unfamiliar term (ROAS, CPIK, adstock, incremental, reference window…) | `references/glossary.md` |
| A vague, high-level, or high-stakes ask that needs clarifying before you run anything | `references/consultation.md` |
