# Channel performance & diagnostics

The playbook for questions about **one channel or a comparison across channels** —
ROI/efficiency ranking, contribution, carryover, saturation, reach & frequency,
single-channel spend what-ifs, and whether the model can be trusted. For
**whole-budget allocation/reallocation** ("how should I split my budget", target
ROAS/mROAS), stop and use `budget-optimization.md` instead — that is a
different (asynchronous) tool.

Before anything here, complete the golden path (settle the model, then open its
`get_model_overview`) and read `available_tool_options`: it is authoritative over
this file for which tools/metrics are legal on **this** model. If a tool or metric
is not listed there, do not call it. Revenue-vs-KPI and RF gating are summarized in
context below; the full matrix is `taxonomy.md`. Terms (ROAS, mROI,
CPIK, adstock, contribution, saturation, base vs. incremental) are defined in
`glossary.md` — this file interprets results, it does not re-teach them.

These tools are **read-only and synchronous**: call, get the answer. They also do
not restate their own input schemas here — call the tool for parameter types,
`output_type` enums, and filters; the names below are for routing and reading the
result.

## Route the question

| The question is about… | Tool | Read this from the result |
| --- | --- | --- |
| Rank/compare channels by ROI, CPIK, or marginal efficiency | `get_channel_summary` | one metric per channel; pick the `output_type` that matches the metric asked |
| Before/after ROI or efficiency shifts (changepoint models) | `get_channel_summary` | `roi_over_time` (revenue-capable) or `cpik_over_time` (any outcome): one estimate per modeled changepoint interval |
| How much outcome each channel drove (share / over time) | `get_contribution` | per-channel incremental contribution, total or by time |
| Base vs. incremental — what media caused vs. what would happen anyway | `get_contribution` | one call returns both: each channel's incremental contribution plus a `baseline` row for everything else (on a full-funnel model, also a brand-equity row — `full-funnel.md`) |
| Brand-building / indirect effects (full-funnel models) | `get_funnel_breakdown` | direct vs indirect per channel; mediator lift in native units |
| Carryover / how long an effect lasts after exposure | `get_adstock_decay` | decay curve (`adstock_decay`) or decay-rate parameter alpha (`alpha_summary`; fields `alpha_mean` etc.) per channel, where a higher alpha means a slower fade (longer-lasting effect); never a saturation measure |
| Saturation / diminishing returns / "what if we spend more or less" | `get_response_curves` | outcome across a *range* of spend per channel |
| Reach & frequency, optimal frequency | `get_reach_frequency` | ROI across frequency levels + optimal frequency (**RF models only**; on a KPI-only model this `roi` is KPI units per spend, not revenue) |
| Single-channel spend what-if ("add $X/week to search → ROI?") | `get_spend_scenario` | base vs. new outcome + the efficiency triplet |
| Does the model fit / can I trust it | `get_model_fit` | expected vs. actual, baseline, residual over time |
| All raw series for one channel (spend, impressions, reach/freq) | `get_channel_data` | one long table across all channels; use `get_training_data` for non-channel series |

## Reading each result

**`get_channel_summary` — ranking and efficiency.** One row per channel for the
metric you request. `roi`/`marginal_roi` exist **only on revenue-capable models**;
on a KPI-only model they return `metric_not_supported` — fall back to
`cpik`/`marginal_cpik`, which are valid everywhere (`taxonomy.md`).
Direction depends on the metric: **ROI higher is better; CPIK lower is better** —
state which you ranked on, because they sort in opposite directions. Average ROI
answers "which channel paid off historically"; **marginal** ROI answers "where does
the *next* dollar work" — do not use average ROI to argue for adding budget. This
tool's paid summary view also carries per-channel **KPI lift**, so you can rank by
contribution *magnitude* here; reach for `get_contribution` when the question is
specifically about contribution *share* or its trend over time. To explain *why* a
channel ranks where it does, pair this with the response curve.
ROI, marginal ROI, CPIK and marginal CPIK come as one figure per time window, not a weekly
series; follow the "one figure per time window" rule in `SKILL.md`.

**`get_channel_summary` (`roi_over_time` / `cpik_over_time`) — before/after shifts
on changepoint models.** Available only when `get_model_overview` reports
`has_changepoints: true` (`roi_over_time` also requires revenue capability;
`cpik_over_time` works on any outcome type). Returns one estimate per modeled
changepoint interval (`interval`, `start_date`, `end_date`) — still not a weekly
series — and **only for channels that have changepoints** (static paid channels
are omitted even if requested in `channels`). It always spans the **full training
timeline**: `geos` and `channels` are honored (and `use_kpi` on `roi_over_time`),
while `start_date`, `end_date`, `aggregate_times`, and `include_non_paid` are
ignored and listed in `ignored_filters` (as is `use_kpi` on `cpik_over_time`,
which is always KPI-denominated). Always report credible intervals
(`ci_lo`/`ci_hi`) alongside the mean; if consecutive intervals' credible intervals
overlap heavily, caution that the apparent shift is uncertain rather than calling
it a proven before/after change.

**`get_contribution` — base vs. incremental in one call.** Contribution is the
**incremental** outcome each channel drove — the lift media caused, at its
historical spend. The aggregate view gives each channel's share; the by-time view
gives the trend. By default the result already includes a **`baseline`** row
alongside the channels — what would have happened with no paid media: organic
demand, seasonality, price — so a single call covers both halves of "base vs.
incremental." (On a full-funnel model the baseline is the no-paid-media outcome
less the brand-equity rest; leaving out non-paid rows makes it larger, because it
absorbs them.) On a full-funnel model, paid rows include their brand-building effect
(with direct / indirect columns) and each brand signal appears only as its
brand-equity rest, which is part of the total; never add the brand signal's
full effect on top of the paid channels (`full-funnel.md`).
Only reach for `get_channel_summary`'s baseline summary view when you need the
baseline's own **credible interval** (mean/median/ci_lo/ci_hi; single
models only — a full-funnel model's adjusted baseline has none); the contribution view gives a point share,
not a range. Note contribution is a **single point at historical spend** — it cannot
tell you what happens if you spend more; that is the response curve's job (glossary:
"contribution vs. response curve").

**`get_adstock_decay` — carryover.** Shows how fast a channel's effect fades after
exposure: a slow decay means today's spend keeps paying out for several periods (a
reason short-window ROI understates a channel); a fast decay means the effect is
nearly all immediate. Compare curves across channels to say which have the
longest-lasting impact. This is about *timing of effect*, not *how much* — do not
read an ROI off it. Adstock is **national and full-window** — the decay curve comes
from a posterior parameter with no geo or time dimension, so it cannot be filtered
to a date range or a single market. Never label a decay chart with a story's date
window or geo. If you pass those filters, the response lists them under
`ignored_filters`. The response always states its `scope`, whether or not you
pass filters. On a full-funnel model this is each channel's own carry-over, not
its brand-building path; the brand signals themselves also appear as
organic-media rows there, showing their own carry-over.

**`get_response_curves` — saturation and spend sensitivity.** Outcome across a
*range* of spend per channel. A curve still climbing steeply = headroom; a flat curve
= saturated, extra spend barely moves outcome (glossary: "saturation"). This is the
tool for "what if we double search spend". **Saturation is a reading, not a flag** —
no field says `saturated: true`; you infer it from the curve's shape, and confirm
with marginal ROI from `get_channel_summary` (a channel is over-invested when its
curve has flattened *and* marginal ROI has fallen below your hurdle — the full
headroom-vs-saturation reasoning is `budget-optimization.md`, teaching
point 2). Reading beyond the historical spend range is the least reliable part of
the curve — treat large extrapolations skeptically.

**`get_reach_frequency` — optimal frequency (RF models only).** Returns expected ROI
across weekly frequency levels plus the optimal frequency per channel — use it to
answer "how many times should each person see the ad". It is gated on model
*structure*: only models with reach/frequency channels expose it. On a non-RF model
it is absent from `available_tool_options` and returns `metric_not_supported` — this
is independent of the revenue axis (`taxonomy.md`); do not offer frequency
advice for a non-RF model. On a **KPI-only** RF model, this `roi` is still returned
(higher is better) but is expressed in **KPI units per spend, not revenue** —
Meridian computes it against the model's native objective, unlike
`get_channel_summary`'s `roi`/`marginal_roi`, which are revenue-only and unavailable
there.

**`get_spend_scenario` — single-channel what-if.** Simulates one channel at a base
and an increased spend level. **Inputs are PER TIME UNIT** (e.g. per week), not a
lump sum for the whole window — frame the question and the answer in per-period
terms. Read `outcome_mode` first (`revenue` → efficiency is ROI/mROI, higher better;
`kpi` → CPIK/mCPIK, lower better); it decides the direction of every number. The
result carries an **efficiency triplet**:
- `efficiency` — at the base spend (the channel's current efficiency),
- `marginal_efficiency` — of the **added** spend alone (the ROI/CPIK of the extra
  dollars); this is what decides whether the increase is worth it,
- `efficiency_at_new` — the blended efficiency at the new total.

Judge the increase on `marginal_efficiency`, not `efficiency`: a channel with great
base ROI can still have poor marginal ROI once saturated. There is **no
"move budget from A to B" tool** — model a shift as two scenarios (A lower, B higher)
and compare B's `marginal_efficiency` on the added dollars against A's on the removed
ones (see `budget-optimization.md`, teaching point 1).

**`get_model_fit` — model trust.** Per time period it returns `expected` (model),
`actual` (observed), `baseline` (no-media), and `residual` (`actual − expected`),
with credible intervals on expected and baseline (on a full-funnel model the
adjusted baseline has none). How to talk about it: the model
tracks reality well when expected sits close to actual and residuals are small and
patternless. Watch for **structured** residuals — a run of same-sign residuals, or
big misses around promotions/launches — which mean the model is missing something and
its channel estimates deserve more caution. It returns one aggregated national series
(a `geos` filter fits selected markets but still aggregates; no per-geo breakdown).
This tool does not return a single fit score (no R²/goodness-of-fit number) — describe
fit from the expected-vs-actual gap and the residual pattern, and never invent a
percentage.

## Credible intervals — say the range, not just the point

Meridian is Bayesian: every estimate is a distribution. `get_channel_summary`,
`get_response_curves`, `get_reach_frequency`, `get_adstock_decay` (the decay
curve view), and `get_model_fit` report means with `ci_lo`/`ci_hi`;
`get_spend_scenario`'s `base_outcome`/`new_outcome` carry the interval too
(`get_channel_data` is a raw series, not an estimate, so it has no CI).
`get_contribution` shares, `get_adstock_decay`'s carry-over parameter summary,
and optimization results are means only: no interval to report, so corroborate
a close call with the channel summary's interval. **Always
report the interval with the mean.** A wide interval means low confidence, not a
precise number — and a ranking whose channels' intervals overlap heavily is not a
reliable ranking, so say the order is uncertain rather than presenting a false
precise winner. (Full discipline: `glossary.md`, "credible interval".) Exception: on
full-funnel models the direct / indirect / brand-equity split, and the baseline
beside it, have no interval — they are mean estimates.
