"""Effect of multi-day data gaps on the Stage-1 SDE of signals with two or three transits (Paper I, Section 3.2).

Box transits with a fixed box SNR of 60 are added to white noise on real TESS-SPOC time stamps and searched with the Stage-1 BLS.
Arms: Sector 83 as observed, Sector 83 with the gaps of a Sector 86 star imposed, Sector 86 as observed.

python -m scripts.sde_gap_test [--cache DIR]
"""
import argparse
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

from pipeline.worker import MAX_PERIOD_DAYS, SDE_THRESHOLD, _constrained_bls

N_STARS, N_DRAWS, SNR, SIGMA, DUR = 8, 10, 60.0, 1e-3, 0.11
MIN_GAP = 0.15


def times(row, cache):
    path = os.path.join(cache, f"{row.sector}_{row.tic_id}.npz")
    if not os.path.exists(path):
        from pipeline.preprocessing import read_lightcurve_from_uri
        lc = read_lightcurve_from_uri(row.data_uri, timeout=60, quality_bitmask="hard")
        np.savez(path, t=np.asarray(lc.time.value, float), f=np.asarray(lc.pdcsap_flux.value, float))
    d = np.load(path)
    return d["t"][np.isfinite(d["t"]) & np.isfinite(d["f"])]


def impose_gaps(t, donor):
    """Drop the cadences of t that fall in the gaps of donor, both measured from their first cadence."""
    a, b, keep = donor - donor[0], t - t[0], np.ones(len(t), bool)
    for x, g in zip(a[:-1], np.diff(a)):
        if g > MIN_GAP:
            keep &= ~((b > x) & (b < x + g))
    return t[keep]


def trial(job):
    arm, t, seed = job
    rng = np.random.default_rng(seed)
    while True:
        period = float(np.exp(rng.uniform(np.log(4), np.log(MAX_PERIOD_DAYS))))
        t0 = t[0] + rng.uniform(0, period)
        epoch = np.round((t - t0) / period)
        inside = np.abs(t - t0 - epoch * period) < DUR / 2
        n_tr = len(np.unique(epoch[inside]))
        if n_tr in (2, 3) and inside.sum() >= 40:
            break
    f = 1 + rng.normal(0, SIGMA, len(t))
    f[inside] -= SNR * SIGMA / np.sqrt(inside.sum())
    p, power, *_ = _constrained_bls(t, f, min(MAX_PERIOD_DAYS, np.ptp(t) / 2.2))
    i = np.nanargmax(power)
    return dict(arm=arm, n_tr=n_tr, sde=(power[i] - np.nanmean(power)) / np.nanstd(power),
                rel_std=np.nanstd(power) / power[i], period_ok=int(abs(p[i] / period - 1) < 0.01))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "gezegen_lc_gaps"))
    cache = ap.parse_args().cache
    os.makedirs(cache, exist_ok=True)
    q = pd.read_csv(os.path.join("data", "tic_queue_v4.csv"))
    q = q[q.tic_id % 20 == 0]
    stars = {s: q[q.sector == s].sample(N_STARS, random_state=1) for s in (83, 86)}
    with ThreadPoolExecutor(4) as ex:
        t = {s: list(ex.map(lambda r: times(r, cache), g.itertuples())) for s, g in stars.items()}
    for s in t:
        print(f"S{s}: longest gap per star (d)", sorted(round(float(np.diff(x).max()), 1) for x in t[s]))
    jobs = []
    for k in range(N_STARS):
        for arm, x in (("S83", t[83][k]), ("S83 + S86 gaps", impose_gaps(t[83][k], t[86][k])), ("S86", t[86][k])):
            jobs += [(arm, x, [k, d]) for d in range(N_DRAWS)]
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2))) as ex:
        r = pd.DataFrame(ex.map(trial, jobs, chunksize=4))
    r["detected"] = ((r.sde >= SDE_THRESHOLD) & (r.period_ok == 1)).astype(int)
    print(r.groupby(["arm", "n_tr"]).agg(n=("sde", "size"), detected=("detected", "sum"), period_ok=("period_ok", "sum"),
                                         sde=("sde", "median"), rel_std=("rel_std", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
