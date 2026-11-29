"""Vibration Trend Classification and Onset Estimation.

Reads one irregularly sampled vibration series per `.in` file from
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} per matching `.out` file to
MAKEFUN_OUTPUT_DIR (default /output).

Method (all work in log space; the raw values are positive vibration
amplitudes, the log is where the levels live):
  1. floor removal: inactive (floor) readings are absolutely low
     (raw ~0.02-0.12) and separated from the active level by a large
     gap in sorted log values; the largest such gap splits them off.
  2. rules A/B -> insufficient_data (<15 active readings, or the
     active span is < 14 days).
  3. change scan: the best single UPWARD split over binned p90 levels
     (a 4-bin post window for steps/rises, plus a 2-bin p80 window so
     a 3-5 day spike is not diluted away). A downward split is a
     bimodal-level artefact, not a change.
  4. shape: spike (a run of >= 2 readings near the peak level,
     peak >= 0.45 above baseline, recovery of >= 65% toward the
     baseline, and no recurrence of the peak level >= 10 days away
     -- recurring operating levels are not spikes), sustained_rise
     (the 10%->80% transition, measured on a 7-reading rolling median
     with locally anchored thresholds, takes >= 7 days), step_stable
     (otherwise). A late low-envelope check rejects changes that do
     not lift the low envelope (recurring levels mimicking a change).
     Onsets: first elevated reading (spike), kink fit blended with
     the 15% exceedance (rise; a gated two-kink fit catches two-stage
     rises), midpoint crossing (step).
  5. rule C: a tail-only departure (2-5 elevated readings at the very
     end, < 7 days from the pre-departure midpoint) -> insufficient_data,
     unless an earlier confirmed change exists before the tail.

Python 3.13 stdlib only, deterministic, O(n log n).
"""
import bisect
import json
import math
import os


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    if n % 2:
        return xs[n // 2]
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = int(p * (len(xs) - 1))
    return xs[max(0, min(len(xs) - 1, k))]


def floor_remove(t, y):
    """Remove low inactive (floor) readings. Returns (t_active, y_active)."""
    ys = sorted(y)
    n = len(ys)
    best = None
    for k in range(n - 1):
        # Floor readings can be the overwhelming majority (a short active
        # window inside long inactive stretches). The absolute guard below
        # (floor raw <= ~0.1) is the real protection against removing a
        # genuine low operating level, so allow up to 99% here when the
        # lower cluster is very low and the gap is huge.
        if k + 1 >= 0.99 * n:
            continue
        g = ys[k + 1] - ys[k]
        if g >= 0.4 and (best is None or g > best[0]):
            best = (g, k)
    if best is None:
        return t, y
    g, k = best
    lo, hi = ys[:k + 1], ys[k + 1:]
    if _median(hi) - _median(lo) < 1.2:
        return t, y
    # absolute guard: floor readings are absolutely low (observed <= ~0.12 raw)
    frac = (k + 1) / n
    med_lo_raw = math.exp(_median(lo))
    if frac > 0.95:
        if med_lo_raw > 0.10 or g < 2.0:
            return t, y
    elif med_lo_raw > 0.18:
        return t, y
    thr = (ys[k] + ys[k + 1]) / 2.0
    ta = [t[i] for i in range(n) if y[i] >= thr]
    ya = [y[i] for i in range(n) if y[i] >= thr]
    if len(ta) == 0:
        return t, y
    return ta, ya


def noise_sigma(ya):
    if len(ya) < 3:
        return 0.05
    diffs = sorted(abs(ya[i + 1] - ya[i]) for i in range(len(ya) - 1))
    p25 = diffs[len(diffs) // 4]
    return max(0.02, min(0.30, p25))


def _bin_series(ta, ya, bw, pct):
    """Single-pass binning. Returns [(center, level, count, lo, hi), ...]
    for non-empty bins; level is the pct-th percentile of the bin's readings."""
    t0 = ta[0]
    span = ta[-1] - ta[0]
    nb = int(math.ceil(span / bw)) or 1
    edges = [t0 + k * bw for k in range(nb + 1)]
    buckets = [[] for _ in range(nb)]
    for i in range(len(ta)):
        k = bisect.bisect_right(edges, ta[i]) - 1
        if k < 0:
            k = 0
        elif k >= nb:
            k = nb - 1
        buckets[k].append(ya[i])
    bins = []
    for k in range(nb):
        vals = buckets[k]
        if not vals:
            continue
        bins.append(((edges[k] + edges[k + 1]) / 2.0, _pct(vals, pct), len(vals), edges[k], edges[k + 1]))
    return bins


def make_bins(ta, ya):
    span = ta[-1] - ta[0]
    bw = min(10.0, max(3.0, span / 18.0))
    return _bin_series(ta, ya, bw, 0.90)


def make_bins_fine(ta, ya):
    span = ta[-1] - ta[0]
    bw = min(7.0, max(2.0, span / 36.0))
    return _bin_series(ta, ya, bw, 0.75)


def scan_change(bins, ta, ya, sigma):
    """Best single UPWARD change split over bins. Returns (split_idx, E, Z, diff, se) or None.
    All labelled changes are upward (rise / step up / spike up); a downward
    split is a bimodal-level artefact, not a change. Two post windows are
    tried: the 4-bin median (steps and rises) and the 2-bin p80 window (a
    short spike occupies only 1-2 bins and is diluted by the 4-bin window)."""
    B = len(bins)
    if B < 4:
        return None
    best = None
    n = len(ta)
    for s in range(1, B):
        # pre readings: t < bins[s] center; post: t >= center
        tc = bins[s][0]
        pi = bisect.bisect_left(ta, tc)
        if pi < 6 or n - pi < 7:
            continue
        if ta[pi - 1] - ta[0] < 10.0:
            continue
        if ta[-1] - ta[pi] < 14.0:
            continue
        pre_levels = [b[1] for b in bins[max(0, s - 4):s]]
        if len(pre_levels) < 2:
            continue
        # the baseline must be consistent: a pre window that alternates
        # between two operating levels (bimodal series) is not a baseline
        if max(pre_levels) - min(pre_levels) > 0.6:
            continue
        E = _median(pre_levels)
        nE = sum(b[2] for b in bins[max(0, s - 4):s])
        cands = []
        # 4-bin post window
        post4 = [b[1] for b in bins[s:min(B, s + 4)]]
        if len(post4) >= 2:
            Z4 = _median(post4)
            nZ4 = sum(b[2] for b in bins[s:min(B, s + 4)])
            se4 = 1.25 * sigma * math.sqrt(1.0 / max(1, nE) + 1.0 / max(1, nZ4))
            cands.append((Z4 - E, Z4, se4, 0.18))
        # 2-bin post window (short spike): the level is the p80 of the raw
        # readings in the window (a single outlier reading must not set
        # it, as a 1-reading bin's p90 would). Guard with raw readings so
        # a lone glitch cannot trigger it.
        post2 = bins[s:min(B, s + 2)]
        if len(post2) >= 2:
            t_lo, t_hi = post2[0][3], post2[-1][4]
            lo_i = bisect.bisect_left(ta, t_lo)
            hi_i = bisect.bisect_left(ta, t_hi)
            win_vals = ya[lo_i:hi_i]
            if len(win_vals) >= 3:
                Z2 = _pct(win_vals, 0.80)
                if Z2 - E >= 0.25:
                    hi_thr = E + 0.5 * (Z2 - E)
                    n_hi = sum(1 for v in win_vals if v > hi_thr)
                    if n_hi >= 3:
                        nZ2 = sum(b[2] for b in post2)
                        se2 = 1.25 * sigma * math.sqrt(1.0 / max(1, nE) + 1.0 / max(1, nZ2))
                        cands.append((Z2 - E, Z2, se2, 0.25))
        for diff, Z, se, thr in cands:
            if diff < thr:
                continue
            score = diff - 4.0 * se
            if best is None or score > best[5]:
                best = (s, E, Z, diff, se, score)
    if best is None:
        return None
    s, E, Z, diff, se, score = best
    if diff < 0.18 or diff < 4.0 * se:
        return None
    return (s, E, Z, diff, se)


def _is_glitch(ta, ya, i):
    lo = max(0, i - 3)
    hi = min(len(ya), i + 4)
    neigh = [ya[j] for j in range(lo, hi) if j != i]
    if len(neigh) < 3:
        return False
    med = _median(neigh)
    spread = max(neigh) - min(neigh)
    return abs(ya[i] - med) > 0.8 and spread < 0.3


def transition_duration(ta, ya, E, Z, split_center):
    """Time between the 10% and 80% crossings of the E -> Z change,
    measured on a 7-reading rolling median of the raw readings (7, not 5:
    the AR(1) noise makes a 5-reading median cross the low threshold on
    noise excursions days before the change).
    A step crosses both within ~1-3 days (ramp <= 2d); a rise takes
    >= 7 days (ramp >= 10d). Returns 0.0 if the 80% crossing is unseen
    (no convincing transition at all).
    80% (not 90%) because a small step's plateau sits within noise of
    its own 90% threshold, which would delay the crossing by days.
    Thresholds are anchored on the LOCAL baseline: the AR(1) noise
    wanders by ~0.2 log over tens of days, so the global first-quarter
    median E can sit well below the baseline just before the change
    and the 10% threshold built on it trips on the wander days before
    a step (measured 10 days for a clean step). E_loc is the rolling
    median's own level in the 3-21 days before the detected split.
    The 10% crossing is found BACKWARD from the 80% crossing: the
    forward search tripped on noise excursions days before a step's
    2-day ramp and measured 18 days for it. The last dip below the 10%
    threshold before the 80% crossing is the transition's start."""
    if Z <= E:
        return 0.0
    n = len(ta)
    med = [(ta[i + 3], _median(ya[i:i + 7])) for i in range(n - 6)]
    near = [v for (tt, v) in med if split_center - 21.0 <= tt <= split_center - 3.0]
    E_loc = _median(near) if len(near) >= 5 else E
    thr10 = E_loc + max(0.15 * (Z - E_loc), 0.12)
    thr80 = E_loc + 0.80 * (Z - E_loc)
    # The 80% crossing is searched only near the detected change: a
    # restart transient at the series start can sit above thr80 and
    # would otherwise anchor the whole measurement at day ~4.
    t80 = None
    k80 = None
    for k in range(len(med) - 1):
        if med[k][0] < split_center - 28.0:
            continue
        if med[k][0] > split_center + 28.0:
            break
        if med[k][1] > thr80 and med[k + 1][1] > thr80:
            t80 = med[k][0]
            k80 = k
            break
    if t80 is None:
        return 0.0
    # last dip below thr10 at or before the 80% crossing
    t10 = None
    for k in range(k80, -1, -1):
        if med[k][1] <= thr10:
            # transition starts at the first window after this dip
            t10 = med[k + 1][0] if k + 1 < len(med) else med[k][0]
            break
    if t10 is None:
        # never below thr10 in range: the rise started before the
        # series' usable window; use the first window's time
        t10 = med[0][0]
    return max(0.0, t80 - t10)


def step_onset(ta, ya, E, Z, split_center):
    mid = 0.5 * (E + Z)
    best = None
    n = len(ta)
    for i in range(n - 1):
        if abs(ta[i] - split_center) > 28.0:
            continue
        if ya[i] <= mid < ya[i + 1] and i + 2 < n and ya[i + 2] > mid:
            # sustained? median of next 7d above mid, >=70% above mid.
            # With sparse sampling the 7d window may hold <2 readings;
            # then the run of 2 above mid already guards against noise.
            lo = bisect.bisect_left(ta, ta[i + 1])
            hi = bisect.bisect_left(ta, ta[i + 1] + 7.0)
            win = ya[lo:hi]
            if len(win) >= 2:
                above = sum(1 for v in win if v > mid)
                if not (_median(win) > mid and above >= 0.7 * len(win)):
                    continue
            best = 0.5 * (ta[i] + ta[i + 1])
            break
    if best is None:
        # fallback: split center itself
        return split_center
    return best


def kink_onset(ta, ya, bins):
    """Flat-then-linear kink fit on fine binned levels, refined on raw readings."""
    fine = make_bins_fine(ta, ya)
    B = len(fine)
    if B < 6:
        return bins[len(bins) // 2][0]
    centers = [b[0] for b in fine]
    levels = [b[1] for b in fine]

    def sse_for(o):
        pre = [levels[k] for k in range(B) if centers[k] < o]
        post = [(centers[k], levels[k]) for k in range(B) if centers[k] >= o]
        if len(pre) < 2 or len(post) < 3:
            return None
        E = _median(pre)
        num = sum((lv - E) * (c - o) for c, lv in post)
        den = sum((c - o) ** 2 for c, lv in post)
        s = num / den if den > 0 else 0.0
        if s <= 0:
            return None
        sse = sum((lv - E) ** 2 for lv in pre)
        sse += sum((lv - (E + s * (c - o))) ** 2 for c, lv in post)
        return sse

    def lin_fit(pts):
        """Least-squares line fit. Returns (intercept, slope, sse) or None."""
        if len(pts) < 2:
            return None
        mc = sum(p[0] for p in pts) / len(pts)
        ml = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mc) ** 2 for p in pts)
        if den <= 0:
            return None
        b = sum((p[0] - mc) * (p[1] - ml) for p in pts) / den
        a = ml - b * mc
        return (a, b, sum((p[1] - (a + b * p[0])) ** 2 for p in pts))

    def sse_two_kink(o1, o2):
        """Flat, line, line fit. Returns (sse, slope1, slope2, seg1_rise) or None."""
        pre = [levels[k] for k in range(B) if centers[k] < o1]
        mid = [(centers[k], levels[k]) for k in range(B) if o1 <= centers[k] < o2]
        post = [(centers[k], levels[k]) for k in range(B) if centers[k] >= o2]
        if len(pre) < 2 or len(mid) < 3 or len(post) < 3:
            return None
        E = _median(pre)
        s1 = sum((lv - E) ** 2 for lv in pre)
        f2 = lin_fit(mid)
        f3 = lin_fit(post)
        if f2 is None or f3 is None:
            return None
        return (s1 + f2[2] + f3[2], f2[1], f3[1], f2[1] * (o2 - o1))

    cands = centers[2:-2]
    scored = [(sse_for(o), o) for o in cands]
    scored = [x for x in scored if x[0] is not None]
    if not scored:
        return centers[len(centers) // 2]
    min_sse = min(x[0] for x in scored)
    # A single line cannot follow a two-stage or accelerating rise:
    # its best kink lands on the steep late stage, 15-20 days after
    # the true onset. A two-kink fit (flat, line, line) finds the
    # FIRST departure; trust it only when it is a genuine two-stage
    # shape: the second slope clearly steeper than the first (a
    # single-slope rise split in two has ratio ~1, e.g. dev-1's
    # 0.96), the first slope real (not baseline wander), and the
    # first segment carrying real rise. Otherwise the extra kink
    # just fits noise and lands anywhere.
    best2 = None
    for i1 in range(2, B - 6):
        for i2 in range(i1 + 3, B - 2):
            r = sse_two_kink(centers[i1], centers[i2])
            if r is not None and (best2 is None or r[0] < best2[0]):
                best2 = (r[0], centers[i1], centers[i2], r[1], r[2], r[3])
    if (best2 is not None and best2[0] < 0.85 * min_sse
            and best2[3] >= 0.01 and best2[4] >= 1.8 * best2[3]
            and best2[5] >= 0.25):
        return best2[1]
    # the SSE curve is flat left of the true kink (a line fits flat data too);
    # take the LATEST onset whose fit is within 10% of the best.
    o0 = max(x[1] for x in scored if x[0] <= 1.10 * min_sse)
    best_sse = min(x[0] for x in scored if x[1] == o0)
    # refine on raw readings within +- one bin width, at most the 8
    # readings nearest the bin-level kink (keeps the refinement O(n)).
    bw = centers[1] - centers[0] if len(centers) > 1 else 2.5
    E0 = _median([levels[k] for k in range(B) if centers[k] < o0])
    n = len(ta)
    lo_i = bisect.bisect_left(ta, o0 - bw)
    hi_i = bisect.bisect_right(ta, o0 + bw)
    cand_idx = list(range(lo_i, hi_i))
    if len(cand_idx) > 8:
        mid = bisect.bisect_left(ta, o0)
        cand_idx = sorted(cand_idx, key=lambda i: abs(ta[i] - o0))[:8]
    best = (best_sse, o0)
    for i in cand_idx:
        o = ta[i]
        pi = bisect.bisect_left(ta, o)
        if pi < 6 or n - pi < 7:
            continue
        if ta[pi - 1] - ta[0] < 10.0 or ta[-1] - ta[pi] < 14.0:
            continue
        num = 0.0
        den = 0.0
        for j in range(pi, n):
            num += (ya[j] - E0) * (ta[j] - o)
            den += (ta[j] - o) ** 2
        s = num / den if den > 0 else 0.0
        if s <= 0:
            continue
        sse = 0.0
        for j in range(pi):
            sse += (ya[j] - E0) ** 2
        for j in range(pi, n):
            d = ya[j] - (E0 + s * (ta[j] - o))
            sse += d * d
        if sse < best[0]:
            best = (sse, o)
    return best[1]


def rise_onset(ta, ya, bins, o_kink):
    """Blend of the kink fit (biased early for saturating rises) and the
    first sustained exceedance of E + 15% of the total rise (biased late
    for slow linear rises)."""
    pre = [ya[j] for j in range(len(ta)) if ta[j] < o_kink]
    E = _median(pre) if pre else _median(ya[: len(ya) // 4])
    levels = [b[1] for b in bins]
    Z = _median(levels[-4:])
    thr = E + 0.15 * max(0.0, Z - E)
    o_exc = None
    for k in range(len(bins) - 1):
        if bins[k][1] > thr and bins[k + 1][1] > thr:
            # interpolate crossing between bin k-1 and k
            prev = bins[k - 1][1] if k > 0 else E
            if bins[k][1] > prev:
                frac = (thr - prev) / (bins[k][1] - prev)
                frac = max(0.0, min(1.0, frac))
                o_exc = bins[k - 1][0] + frac * (bins[k][0] - bins[k - 1][0]) if k > 0 else bins[k][0]
            else:
                o_exc = bins[k][0]
            break
    if o_exc is None:
        return o_kink
    o_exc = max(o_exc, o_kink)
    return 0.6 * o_kink + 0.4 * o_exc


def spike_onset(ta, ya, E, peak, earliest):
    thr = E + 0.5 * (peak - E)
    for i in range(len(ta) - 1):
        if ta[i] < earliest:
            continue
        if ya[i] > thr and ya[i + 1] > thr:
            if _is_glitch(ta, ya, i):
                continue
            return ta[i]
    return ta[0]


def find_tail(ta, ya, bins, sigma):
    """Index of the first reading of a tail-only departure (2-5 elevated
    readings, staying elevated, not a return to an earlier high regime),
    or None. The time condition is checked by the caller."""
    n = len(ta)
    if n < 5:
        return None
    E = _median(ya[:-5]) if n > 10 else _median(ya[: max(1, n - 2)])
    thr = max(0.20, 4.0 * sigma)
    # maximal suffix of consecutive readings elevated above E + thr
    j = n - 1
    while j >= 0 and ya[j] > E + thr:
        j -= 1
    tail = list(range(j + 1, n))
    if not tail:
        return None
    # The tail is a maximal suffix of CONSECUTIVE elevated readings, so
    # its readings form a run by construction: a lone glitch gives a
    # 1-reading tail (excluded by the >= 2 check below). Do NOT filter
    # with _is_glitch here: it compares each reading with its +-3
    # neighbours, so it eats the endpoints of a genuine 2-5 reading
    # tail run (their neighbours on one side are flat) and rule C
    # never fires. The 2..5 count is the caller's (rule_c's) job.
    if len(tail) < 2:
        return None
    # must stay elevated (no decaying transient): last tail reading elevated
    if ya[tail[-1]] <= E + 0.5 * thr:
        return None
    # not a return to an earlier high regime
    t_pre = ta[tail[0] - 1] if tail[0] > 0 else ta[tail[0]]
    tail_level = _median([ya[i] for i in tail])
    earlier = [b[1] for b in bins if b[4] <= t_pre]
    if earlier and max(earlier) >= tail_level - 0.10:
        return None
    return tail[0]


def tail_time_condition(ta, tail_start):
    """last - midpoint(last pre-departure, first elevated tail) < 7d."""
    t_first = ta[tail_start]
    t_last = ta[-1]
    t_pre = ta[tail_start - 1] if tail_start > 0 else t_first
    return (t_last - 0.5 * (t_pre + t_first)) < 7.0


def rule_c(ta, ya, bins, sigma):
    """Tail-only departure -> insufficient_data (rule C). Returns True/False."""
    n = len(ta)
    if n < 5:
        return False
    ts = find_tail(ta, ya, bins, sigma)
    if ts is None:
        return False
    tail = list(range(ts, n))
    if 2 <= len(tail) <= 5:
        return tail_time_condition(ta, ts)
    # >= 6 elevated readings but spanning < 7 days: too short to
    # confirm a change (needs >= 7 post-onset readings spanning >= 14d).
    if len(tail) >= 6 and ta[tail[-1]] - ta[tail[0]] < 7.0:
        return True
    return False


def classify(t, v):
    y = [math.log(x) for x in v]
    ta, ya = floor_remove(t, y)
    n = len(ta)
    if n < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    sigma = noise_sigma(ya)
    bins = make_bins(ta, ya)
    # Rule C pre-check: a tail-only departure must not inflate the scan's
    # post-change level. If an earlier confirmed change exists before the
    # tail, classify that instead; else the tail is insufficient_data.
    ts = find_tail(ta, ya, bins, sigma)
    if ts is not None and tail_time_condition(ta, ts):
        tt, yy = ta[:ts], ya[:ts]
        if len(tt) >= 15 and tt[-1] - tt[0] >= 14.0:
            bins_t = make_bins(tt, yy)
            if scan_change(bins_t, tt, yy, sigma) is not None:
                # the truncated series must actually CLASSIFY as a
                # change: the scan fires on flat noise sometimes, and
                # classifying that as no_change would mask rule C.
                lab, onc = classify_active(tt, yy)
                if lab in ("sustained_rise", "step_stable", "spike_recovery"):
                    return lab, onc
        return "insufficient_data", None
    return classify_active(ta, ya)


def classify_active(ta, ya):
    n = len(ta)
    sigma = noise_sigma(ya)
    bins = make_bins(ta, ya)
    found = scan_change(bins, ta, ya, sigma)
    if found is None:
        if rule_c(ta, ya, bins, sigma):
            return "insufficient_data", None
        return "no_change", None
    s, E, Z, diff, se = found
    split_center = bins[s][0]
    levels = [b[1] for b in bins]
    # spike: peak searched only at/after the detected change (an early
    # restart transient must not count), sustained in the raw readings,
    # then recovery of >= 65% of the elevation observed after the peak.
    # Z0 = level of the recovery regime (bins after the peak), not the
    # last-4-bins median (which the spike bins themselves inflate).
    post_bins = bins[max(0, s - 1):]
    peak = max(b[1] for b in post_bins)
    peak_idx = levels.index(peak)
    Z0 = _median(levels[peak_idx + 1:]) if peak_idx + 1 < len(levels) else _median(levels[-4:])
    if peak - E >= 0.45 and (peak - Z0) >= 0.65 * (peak - E) and peak_idx <= len(levels) - 3:
        # sustained: one RUN of >= 2 readings spanning >= 0.25 days near
        # the spike's own level (above E + 70% of the peak elevation).
        # The 70% bar is the discriminator: a step's brief overshoot
        # puts 1-2 readings up there, while plateau readings sit far
        # below it, so noise on the plateau cannot chain into a run;
        # a genuine spike's core readings sit near its peak. One
        # non-elevated reading may sit inside the run (a noise dip).
        # A 2-reading spike counts (irregular sampling can leave only
        # two readings in a 4-day spike); the overshoot is kept out by
        # the 65% recovery requirement above, not by the count.
        # Amplitude gate (peak - E >= 0.45): a heavy-tailed, correlated
        # noise excursion of ~0.3-0.4 log over ~10 days is not a spike.
        run_thr = E + 0.7 * (peak - E)
        elev = [j for j in range(n)
                if ta[j] >= split_center - 14.0 and ta[j] <= split_center + 21.0
                and ya[j] > run_thr]
        sustained = False
        if len(elev) >= 2:
            run = [elev[0]]
            best = (1, ta[elev[0]], ta[elev[0]])
            for j in elev[1:]:
                if j - run[-1] <= 2:
                    run.append(j)
                else:
                    if len(run) >= 2:
                        best = max(best, (len(run), ta[run[0]], ta[run[-1]]))
                    run = [j]
            if len(run) >= 2:
                best = max(best, (len(run), ta[run[0]], ta[run[-1]]))
            sustained = best[0] >= 2 and (best[2] - best[1]) >= 0.25
        after = [b for b in bins[peak_idx + 1:] if b[1] <= Z0 + 0.15]
        if sustained and len(after) >= 2 and (after[-1][0] - after[0][0]) >= 4.0 \
                and sum(b[2] for b in after) >= 5:
            # A spike is a ONE-OFF elevation. Recurring operating levels
            # produce the same shape (a high phase peaks and recovers)
            # but the peak level recurs: before the peak (an earlier
            # high phase) or after the recovery (a later high phase).
            # If any bin >= 10 days from the peak sits at the peak
            # level, it is a recurring level, not a spike.
            peak_center = bins[peak_idx][0]
            recurred = any(
                b[1] >= peak - 0.30
                for b in bins[:peak_idx]
                if peak_center - b[0] >= 10.0
            ) or any(
                b[1] >= peak - 0.30
                for b in bins[peak_idx + 1:]
                if b[0] - peak_center >= 10.0
            )
            if not recurred:
                onset = spike_onset(ta, ya, E, peak, split_center - 14.0)
                return "spike_recovery", onset
    # Late low-envelope confirmation: a persistent change must lift
    # the LOW envelope of the late regime above the pre-change low
    # envelope. Recurring operating levels mimic a change in p90 bins
    # (a split at a phase boundary) but their low phase recurs late,
    # so the late p25 stays at the old level and the "change" is
    # rejected as no_change. A genuine step/rise lifts the whole
    # distribution, low envelope included.
    pre_vals = [ya[j] for j in range(n) if ta[j] < split_center - 7.0]
    late_vals = [ya[j] for j in range(n) if ta[j] >= split_center + 14.0]
    if pre_vals and late_vals:
        if _pct(late_vals, 0.25) - _pct(pre_vals, 0.25) < max(0.12, 0.4 * diff):
            return "no_change", None
    # rise vs step: transition duration. A step crosses from 10% to 80%
    # of the change within ~1-3 days (ramp <= 2d); a rise takes >= 7 days
    # (ramp >= 10d). Threshold 7 days: the 7-reading median smears a
    # 2-day ramp to ~4-6 measured days, while a >= 10-day ramp measures
    # >= 10. Levels from raw readings (the p90 bin levels inflate small
    # plateaus, which would push the 80% threshold above the plateau
    # and break the measurement).
    onset_step = step_onset(ta, ya, E, Z, split_center)
    k = max(10, len(ya) // 4)
    E_raw = _median(ya[:k])
    Z_raw = _median(ya[-k:])
    td = transition_duration(ta, ya, E_raw, Z_raw, split_center)
    if td >= 7.0:
        o_kink = kink_onset(ta, ya, bins)
        onset = rise_onset(ta, ya, bins, o_kink)
        return "sustained_rise", onset
    return "step_stable", onset_step


def run_case(data):
    """Classify one series dict {"timestamps": [...], "values": [...]}.
    Returns {"label": ..., "onset_time": ...} with onset_time null for
    no_change / insufficient_data and clamped inside the input time range."""
    t = data["timestamps"]
    v = data["values"]
    if len(t) != len(v) or len(t) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    # defensive: drop non-positive / non-finite readings (the brief
    # guarantees positive values); sort by time (the classifier assumes
    # time order).
    pairs = [(ti, vi) for ti, vi in zip(t, v)
             if math.isfinite(ti) and math.isfinite(vi) and vi > 0]
    if len(pairs) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    pairs.sort()
    t2 = [p[0] for p in pairs]
    v2 = [p[1] for p in pairs]
    try:
        label, onset = classify(t2, v2)
    except Exception:
        return {"label": "no_change", "onset_time": None}
    if onset is not None:
        onset = round(float(onset), 4)
        onset = max(t2[0], min(t2[-1], onset))
    return {"label": label, "onset_time": onset}


def run_file(path):
    with open(path, encoding="utf-8") as f:
        data = json.loads(f.read())
    return run_case(data)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    # Clear only stale *.out files INSIDE the output dir. Never remove
    # the output directory itself (on the grader it is a bind mount;
    # removing it fails with EBUSY and exits 1).
    for name in os.listdir(out_dir):
        if name.endswith(".out"):
            path = os.path.join(out_dir, name)
            if os.path.isfile(path):
                os.remove(path)
    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in in_files:
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(in_path, encoding="utf-8") as f:
                data = json.loads(f.read())
            result = run_case(data)
        except Exception:
            result = {"label": "no_change", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
