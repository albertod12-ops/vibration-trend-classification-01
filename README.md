# Vibration Trend Classification and Onset Estimation

Entry for make.fun's **Vibration Trend Classification and Onset Estimation**
bounty ($20 in USDC):
https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

## What it does

`main.py` (Python 3.13, stdlib only) reads irregularly sampled vibration
series from `MAKEFUN_INPUT_DIR` (default `/input`, one JSON file per case:
`{"timestamps": [...], "values": [...]}`) and writes one JSON result per
case to `MAKEFUN_OUTPUT_DIR` (default `/output`):
`{"label": ..., "onset_time": ...}`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Method

All work is in log space (the raw values are positive vibration amplitudes).

1. **Floor removal** — inactive (floor) readings are absolutely low and
   separated from the active level by a large gap in sorted log values;
   the largest such gap splits them off.
2. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
3. **Change scan** — the best single upward split over binned p90 levels
   (a 4-bin post window for steps/rises, plus a 2-bin p80 window so a
   3–5 day spike is not diluted away). A downward split is a bimodal
   artefact, not a change.
4. **Shape** — spike (a run of ≥ 2 readings near the peak level, peak
   ≥ 0.45 log above baseline, recovery of ≥ 65% toward the baseline, and
   no recurrence of the peak level ≥ 10 days away), sustained_rise (the
   10%→80% transition, measured on a 7-reading rolling median with
   locally anchored thresholds, takes ≥ 7 days), step_stable (otherwise).
   A late low-envelope check rejects changes that do not lift the low
   envelope (recurring levels mimicking a change). Onsets: first elevated
   reading (spike), kink fit blended with the 15% exceedance (rise; a
   gated two-kink fit catches two-stage rises), midpoint crossing (step).
5. **Rule C** — a tail-only departure (2–5 elevated readings at the very
   end, < 7 days from the pre-departure midpoint) is
   `insufficient_data`, unless an earlier confirmed change exists before
   the tail.

Deterministic, O(n log n); a 30,000-reading case classifies in ~0.14 s
(well under the 1.2 s per-case cap).

## Test results

- Kit dev examples: **8/8 PASS** against the reference checker
  (dev-1 sustained_rise 39.6245, dev-2 no_change, dev-3
  insufficient_data, dev-4 step_stable 74.088, dev-5 no_change, dev-6
  step_stable 50.9925, dev-7 spike_recovery 38.9861, dev-8 no_change).
- Self-built synthetic suite (28 cases per seed: rises, steps, spikes,
  no-change with drift/restart/bimodal/glitches, insufficient A/B/C):
  25/28, 23/28, 25/28, 22/28, 20/28 across five seeds. Remaining misses
  are onset estimates on slow-start synthetic rises and label errors on
  harsh weekly-alternating bimodal synthetic cases — both at the edge of
  what the data identifies.
- Grader simulation (§13): runs rc=0 under a bind-mounted output
  directory; it clears only `*.out` files inside the output dir, never
  the directory itself.

## License

MIT — see `LICENSE`.
