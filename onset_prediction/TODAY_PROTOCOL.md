# Three-day luteal phase onset window including today

Version `2026-12-14-onset-today-3d-v1`

This version extends `EVALUATION_PROTOCOL.md`. At 14:00 on day t, the model
estimates the probability that luteal phase onset is recorded on t, t+1 or t+2.
The comparison uses the original t+1, t+2 and t+3 results. The phase labels are
daily, so an onset on t could have occurred before the prediction was made.

The exact onset and unknown-transition rules use the full supplied label
timeline. Each window is positive if any of its three dates has a known onset.
It is negative if all three are known to have no onset. Otherwise the outcome
is unknown. A known onset establishes a positive even if some dates are missing.

Measurements, history windows, sensor requirements, model settings, training-only
preprocessing, validation criteria and metrics follow the original protocol. For
the comparison, reuse the original participant assignments after rechecking
their balance and feasibility on the revised outcome. The outcome is audited
and both model protocols are frozen before fitting. Use the same participant
bootstrap draws across all models and both windows when the participants match.

Compare the pooled estimates for each window on its eligible days. Also compare
estimates on the intersection of eligible day keys to check the effect of scoring
different days. On shared keys each prediction is scored against its own window's
outcome. Calculate paired participant intervals for the full-cohort metric changes.
These intervals are conditional on the fitted models.
