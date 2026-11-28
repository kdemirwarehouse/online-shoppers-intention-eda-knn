# Feature availability audit

**Question:** if we want to predict a purchase *before the session ends* (to trigger a
discount, a chat prompt or a retargeting budget), is every input actually available at that moment?

| Feature | Availability | Why |
|---|---|---|
| `Administrative` | ⚠️ running counter (final total in CSV) | Count of account/admin pages viewed; final session total. |
| `Administrative_Duration` | ⚠️ running counter (final total in CSV) | Seconds on admin pages; final session total. |
| `Informational` | ⚠️ running counter (final total in CSV) | Count of informational pages viewed; final session total. |
| `Informational_Duration` | ⚠️ running counter (final total in CSV) | Seconds on informational pages; final total. |
| `ProductRelated` | ⚠️ running counter (final total in CSV) | Count of product pages viewed; final session total. |
| `ProductRelated_Duration` | ⚠️ running counter (final total in CSV) | Seconds on product pages; final session total. |
| `BounceRates` | ⛔ unsafe / leaky | Google Analytics page-level average over all traffic; computation time unknown, may include the very session being predicted. |
| `ExitRates` | ⛔ unsafe / leaky | Same as BounceRates: page-level GA aggregate, not strictly causal for this session. |
| `PageValues` | ⛔ unsafe / leaky | Average value of pages seen BEFORE a transaction completes. Computed from the outcome itself, so it leaks Revenue. Not available while the session is live. |
| `SpecialDay` | ✅ known at session start | Closeness to a special day (Valentine's, Mother's Day...); calendar. |
| `Month` | ✅ known at session start | Calendar month of the session. |
| `OperatingSystems` | ✅ known at session start | Client OS id, known from the first request. |
| `Browser` | ✅ known at session start | Browser id, known from the first request. |
| `Region` | ✅ known at session start | Region id, known from the first request. |
| `TrafficType` | ✅ known at session start | Acquisition channel id, known from the landing request. |
| `VisitorType` | ✅ known at session start | New / returning visitor, known from cookie at session start. |
| `Weekend` | ✅ known at session start | Whether the session is on a weekend. |

## What this means

* **`PageValues` is the dominant leak.** It is computed from pages that were seen before a
  transaction completed, so it encodes the outcome. `PageValues` alone reaches AP ≈ 0.62 and
  removing it halves every model's score (see `reports/leakage_ablation.md`).
* **`BounceRates` / `ExitRates`** are Google Analytics page-level aggregates. We cannot prove they
  were computed without the current session, so they are excluded from the live scenarios. In
  the ablation they barely matter (AP changes by < 0.01), so excluding them is cheap.
* **Running counters** (`ProductRelated`, durations, ...) are legitimate *during* a session, but the
  CSV only stores the final totals. A deployed model sees partial totals, which are smaller
  than what it was trained on, so real-time performance will be somewhat worse than the benchmark.
  The proper fix is logging clickstream snapshots (e.g. every N page views) and training on those.
* Rows are not timestamped, so we use a stratified random split. A time-based split would be the
  stricter check once timestamps are available.

## Scenarios benchmarked

| Scenario | Features | Use it for |
|---|---|---|
| `full_session` | all 17 | Post-hoc analysis only. **Not** a deployable model. |
| `live_session` | start-of-session + running counters (14) | Real-time scoring while the visitor browses. |
| `session_start` | only start-of-session columns (8) | Landing-page decisions before any click. |
