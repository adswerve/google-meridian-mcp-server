# Glossary

Marketer-facing definitions for the terms used across this skill. For which
metrics are valid on which model, see `taxonomy.md`.

**ROAS / ROI (`roi`)** — Return on ad spend: incremental revenue driven per unit
of spend (3.0 = $3 of revenue per $1 spent). Higher is better. Defined only for
revenue-capable models. This server uses ROAS and ROI interchangeably. On a
full-funnel model this is the total (direct + indirect).

**Marginal ROI / mROAS (`marginal_roi`)** — The ROI of the *next* dollar on a
channel, not its average ROI so far. Because of diminishing returns, mROI is
usually below average ROI; it is what tells you where added budget works
hardest. On a full-funnel model it is a total and does not split into direct and
indirect.

**CPIK** — Cost Per Incremental KPI: spend divided by the extra KPI units it
caused (e.g. cost per incremental conversion). It is the inverse of ROI, so here
**lower is better**. CPIK is the efficiency metric for KPI-only models and is
valid on every model (`cpik`/`marginal_cpik`). On a full-funnel model it is a
total and does not split into direct and indirect.

**Contribution vs. response curve** — Contribution is the outcome a channel
actually drove at its historical spend (a single point or share). A response
curve is the modeled outcome across a *range* of spend levels — it shows how
outcome would move if you spent more or less, which contribution alone cannot.

**Adstock / carryover** — Advertising's effect persists after the exposure:
today's spend keeps driving outcome in later periods, decaying over time.
`get_adstock_decay` shows how fast a channel's effect fades. On a full-funnel
model it describes each channel's own effect, not the slower brand-building
path.

**Saturation / diminishing returns** — Each extra dollar on a channel returns
less than the last as the channel saturates, so response curves bend and flatten.
This is why marginal ROI falls as spend rises and why reallocation usually beats
piling more budget onto one channel.

**Reach & frequency (RF)** — Reach is how many distinct people saw an ad;
frequency is how many times each did. RF channels are modeled on exposure rather
than raw spend; `get_reach_frequency` (RF models only) shows ROI across frequency
levels to find an efficient frequency.

**Base vs. incremental** — Base (baseline) outcome is what would have happened
with no paid media — organic demand, seasonality, price. Incremental outcome is
the lift the media actually caused. MMM credits channels only for the incremental
part; the base is not attributable to any channel. On a full-funnel model, the
brand-equity rest (brand demand that exists anyway) is taken out of the base and
shown as its own row (see `full-funnel.md`). If a contribution view leaves out
non-paid rows, its base absorbs them and is larger.

**Full-funnel model** — A KPI model plus one or more brand-signal models
(e.g. branded search explained by video). Paid channels are credited with both
their direct effect and what they drive through the brand signal
(`full-funnel.md`).

**Direct vs. indirect effect** — Direct is a channel's own pull on the outcome;
indirect is the outcome it causes by building a brand signal. Total = direct +
indirect; `roi` on a full-funnel model is the total.

**Brand equity (rest)** — The part of a brand signal paid media did not build:
demand that exists anyway. If it comes out negative, it is a modelling residual
that keeps the numbers reconciled (paid channels credited with more brand
building than the signal's total), not negative demand. Shown as "`<name>`
(brand equity, rest)", and part of the contribution total; never add the brand
signal's full effect (its raw series, or the brand signal's own units) on top of
the paid channels.

**Changepoint / time-varying media effect** — A discrete before/after step change
in a channel's effectiveness at a known shift date (e.g. a major creative
overhaul, landing-page redesign, or platform change), rather than a smooth
week-by-week curve. Configured per channel; models with changepoints report
`has_changepoints: true` in `get_model_overview` and are mutually exclusive with
full-funnel models.

**Changepoint interval** — One contiguous period between a channel's modeled shift
dates (before the first shift, between consecutive shifts, or from the last shift
through the end of training). Each shift date starts a new interval.
`roi_over_time` and `cpik_over_time` return one estimate per interval (with
credible intervals), and optimization can target the most recent interval
(`latest`, the default), the full historical sequence (`history`, historical runs
only), or a specific earlier interval (`interval` / `intervals`).

**Credible interval (`ci_lo`/`ci_hi`)** — Meridian is Bayesian, so every estimate
is a distribution, not a single number. The credible interval is the plausible
range for the true value; a wide interval means high uncertainty. Always report
it with the mean, and never present the mean as exact.

**Reference window (`reference`, in `run_future_optimization`)** — The historical
window whose cost-per-media-unit, flighting, and revenue-per-KPI are carried
forward as the future period's cost structure. All three modes resolve against
the model's **training data** — none of them have any notion of wall-clock
"today": `trailing` (the last `horizon` periods of the training data, ending at
the model's last training period — "keep recent conditions"; a model trained
through 2025-06 anchors here regardless of the current date), `same_period_last_year`
(the `horizon` periods exactly one year before `start_date` — "plan like the same
season last year"), and `full_history_average` (the average over all training
periods — "use a stable long-run baseline"). Routing detail: `taxonomy.md`.

**Cost multiplier (`cost_multipliers`)** — A per-channel scaling factor applied to
the reference window's carried-forward cost-per-media-unit in a future
optimization. `1.15` = 15% more expensive; below `1.0` = cheaper. Raising a
channel's cost multiplier makes it less efficient, so the optimizer shifts budget
away from it; lowering it does the opposite. Channels omitted default to `1.0`.

**Flighting** — The time-shape of spend across periods within a window (e.g. spend
weighted toward the last two weeks of a quarter rather than spread evenly). In
`run_future_optimization`, flighting is one of the things carried forward from the
chosen reference window — it is not something you set directly.

**Planned allocation (`planned_allocation`)** — Your intended future spend mix,
supplied to `run_future_optimization`. It is the center that spend constraints
bound around, and it appears as the "current"/baseline mix in the result (the
future-run counterpart of `channel_tables.initial`). Values are shares of the
budget (`0.4` = 40%). Naming every non-excluded channel: the shares are scaled to
sum to 1. Naming only some: the named shares are kept as given, and the rest
(1 minus their sum) is split among the channels left out in proportion to their
reference-window spend; a left-out channel with no spend there gets 0. A partial
mix is refused when its shares sum to 1 or more, or when every channel left out
had no reference-window spend. Excluded channels get 0 and do not count as left
out.

**Excluded channels (`excluded_channels`)** — A list of channels to fully pause
in a future optimization: their spend is forced to 0 and reallocated across the
remaining channels (total budget unchanged). This is the *only* way to zero a
channel — a `0/0` spend constraint freezes a channel at its current spend, and
`cost_multipliers`/`planned_allocation` reject 0. Future runs only.

**Assumptions (`assumptions`, in a future optimization result)** — the plan's own
inputs echoed back by `get_optimization_result`: `budget` (the total spend
assumed), `budget_source` — how that budget was arrived at (`explicit`: the user
gave a number; `derived_from_reference`: carried forward from the `reference`
window's spend, scaled to the horizon; `determined_by_target`: implied by a
`target_roas`/`target_mroas` scenario rather than a fixed number) —
`reference_mode` (which reference window was used), `excluded_channels` (which
channels were paused), and `changepoint_effect` (which performance regime was
assumed, or `null` when the default most-recent regime applied). This is the
authoritative record of what a future plan assumed — read the actual assumed values from it rather than reconstructing
the reference window or implied budget by hand, but state them to the user in
plain terms, not as raw enum values (per the "speak the marketer's language"
rule). Future runs only. Full field reference: `budget-optimization.md`.
