"""v4 (S85-86) FLTI completeness -> paper/figures/flti_completeness_v4.pdf + paper/numbers_flti.tex.

Periodic FLTI: data/injection_log_v4.csv (the worker writes v4 rows there; data/injection_log.csv is v2/v3 Sector 1).
  stages: BLS detection (period within 1 %, epoch within the transit, SDE >= 7) -> Stage-1 vetoes -> Tier-1 proxy.
  Tier 1 needs the multi-sector BLS SNR, which the injection log does not record. expected_snr (injected depth / per-point
  noise x sqrt(in-transit points)) >= 7.1 stands in for it: an approximation, not the Tier-1 measurement.
Single-transit FLTI: data/st_injection_log.csv.
  stages: detection (recovered t_mid within T14/2) -> Stage-1 vetoes -> gap_edge rule of scripts.disposition_v4
  (EDGE_DAYS, GAP_MIN_DAYS, same light-curve read as st_rows) at the recovered t_mid.
  The 12:05 UTC 2026-12-09 batch ran before e789aa7, when injections were not added to SAP_FLUX, so every injection there
  could fail the SAP-consistency veto; it is reported but left out of the headline rate.

python -m scripts.completeness_v4 [--cache DIR]
"""
import argparse
import os
import tempfile

import numpy as np
import pandas as pd

from scripts.disposition_v4 import EDGE_DAYS, SNR_MIN, edge_distance

PER_LOG = os.path.join("data", "injection_log_v4.csv")
ST_LOG = os.path.join("data", "st_injection_log.csv")
QUEUE = os.path.join("data", "tic_queue_v4.csv")
FIG = os.path.join("paper", "figures", "flti_completeness_v4.pdf")
TEX = os.path.join("paper", "numbers_flti.tex")
SECTORS = [85, 86]  # v4.0.0 sample; the logs keep growing after it
PRE_SAP_FIX_RUN = "2026-12-09T12:05:48+00:00"  # before e789aa7 (2026-12-09 12:39 UTC)
GAP_FIX_UTC = "2026-12-09T21:42:56+00:00"  # 839dfcd: single-transit GAP_DAYS 0.3 -> 0.15 d
R_EARTH_PER_R_SUN = 109.1  # same constant as pipeline.single_transit
P_BINS = [0.5, 1, 2, 4, 11]
BRIGHT_SNR = 25  # injections that noise alone should not hide
SDE_MIN = 7.0
RP_BINS = [0.5, 1, 2, 4, 8, 22]
DUR_BINS = [1.5, 3, 5, 10]
SNR_BINS = [0, 3.5, 7.1, 10, 15, 25, 50, 1e9]


def wilson(k, n, z=1.0):
    """68 % Wilson interval (lo, hi) for k of n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def load_logs():
    per = pd.read_csv(PER_LOG)
    st = pd.read_csv(ST_LOG)
    per, st = per[per.sector.isin(SECTORS)].copy(), st[st.sector.isin(SECTORS)].copy()
    for name, df in (("periodic", per), ("single", st)):
        bad = df[df.pipeline_version != "v4"]
        assert len(df) and bad.empty, f"{name} log: {len(df)} rows, {len(bad)} not v4"
    rad = pd.read_csv(QUEUE).set_index("tic_id")["rad"]
    per["rad_queue"] = per.tic_id.map(rad)
    per["rp_earth"] = per.rp_rs_inj * per.rad_queue * R_EARTH_PER_R_SUN
    st["rp_earth"] = st.rp_rs_inj * st.r_star * R_EARTH_PER_R_SUN
    return per, st


def light_curve_times(tic, uri, cache):
    """Finite-PDCSAP times of the event-sector light curve, read as scripts.disposition_v4.st_rows reads it."""
    path = os.path.join(cache, f"{tic}.npy")
    if not os.path.exists(path):
        from pipeline.preprocessing import read_lightcurve_from_uri
        for attempt in range(3):
            try:
                lc = read_lightcurve_from_uri(uri, timeout=60, quality_bitmask="default")
                break
            except Exception:
                if attempt == 2:
                    raise
        ok = np.isfinite(lc.pdcsap_flux.value) & np.isfinite(lc.time.value)
        np.save(path, np.asarray(lc.time.value[ok], dtype=np.float64))
    return np.load(path)


def add_gap_edge(st, cache):
    uri = pd.read_csv(QUEUE).set_index("tic_id")["data_uri"]
    st["edge_d"] = np.nan
    for tic in st.loc[st.passed_vetos, "tic_id"].unique():
        t = light_curve_times(tic, uri[tic], cache)
        rows = st.passed_vetos & (st.tic_id == tic)
        st.loc[rows, "edge_d"] = [edge_distance(t, x) for x in st.loc[rows, "t_mid_rec"].astype(float)]
    st["gap_edge"] = st.edge_d < EDGE_DAYS
    st["final"] = st.passed_vetos & ~st.gap_edge
    return st


def grid(df, xcol, xbins, ycol, ybins, ok):
    k = np.zeros((len(ybins) - 1, len(xbins) - 1), int)
    n = np.zeros_like(k)
    xi = np.digitize(df[xcol], xbins) - 1
    yi = np.digitize(df[ycol], ybins) - 1
    for a, b, good in zip(yi, xi, ok):
        if 0 <= a < k.shape[0] and 0 <= b < k.shape[1]:
            n[a, b] += 1
            k[a, b] += bool(good)
    return k, n


def figure(per, st, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "pdf.fonttype": 42})
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})

    # (a) periodic: recovery vs expected SNR, one line per stage
    mid = np.digitize(per.expected_snr, SNR_BINS) - 1
    centers = [np.median(per.expected_snr[mid == i]) for i in range(len(SNR_BINS) - 1)]
    stages = [("BLS detection", per.detected_bls, "#257de0", "o", "-"),
              ("after vetoes", per.passed_vetos, "#f47230", "s", "--")]
    for label, ok, color, marker, ls in stages:
        kn = [(int(ok[mid == i].sum()), int((mid == i).sum())) for i in range(len(SNR_BINS) - 1)]
        frac = np.array([k / n for k, n in kn])
        lo, hi = np.array([wilson(k, n) for k, n in kn]).T
        ax[0].errorbar(centers, frac, yerr=[frac - lo, hi - frac], color=color, marker=marker, ms=4, lw=1.5, ls=ls,
                       capsize=2, elinewidth=0.8, label=label)
    ax[0].axvline(SNR_MIN, color="#666666", lw=0.8, ls=":")
    ax[0].text(SNR_MIN * 1.06, 0.04, "7.1", color="#666666", fontsize=7)
    ax[0].set(xscale="log", ylim=(-0.02, 1.02), xlabel="expected SNR (injected)", ylabel="fraction recovered",
              title="(a) periodic")
    ax[0].legend(frameon=False, fontsize=7, loc="lower right", handlelength=1.6, handletextpad=0.5)
    ax[0].grid(alpha=0.25, lw=0.5)

    def heat(a, k, n, xbins, ybins, xlabel, title):
        frac = np.where(n > 0, k / np.maximum(n, 1), np.nan)
        im = a.imshow(frac, origin="lower", cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (i, j), nn in np.ndenumerate(n):
            if nn:
                label = f"{k[i, j]}/{nn}"
                a.text(j, i, label, ha="center", va="center", fontsize=7 if len(label) < 7 else 5.8,
                       color="#ffffff" if frac[i, j] > 0.35 else "#191919")
        a.set_xticks(np.arange(len(xbins)) - 0.5, [f"{x:g}" for x in xbins])
        a.set_yticks(np.arange(len(ybins)) - 0.5, [f"{y:g}" for y in ybins])
        a.set(xlabel=xlabel, title=title)
        return im

    k, n = grid(per, "p_inj", P_BINS, "rp_earth", RP_BINS, (per.passed_vetos & (per.expected_snr >= SNR_MIN)).values)
    heat(ax[1], k, n, P_BINS, RP_BINS, "injected period (d)", "(b) periodic, final")
    ax[1].set_ylabel(r"injected $R_p$ ($R_\oplus$)")
    clean = st[st.run_utc != PRE_SAP_FIX_RUN]
    k, n = grid(clean, "dur_inj_h", DUR_BINS, "rp_earth", RP_BINS, clean.final.values)
    im = heat(ax[2], k, n, DUR_BINS, RP_BINS, "injected duration (h)", "(c) single transit, final")
    fig.tight_layout()
    cb = fig.colorbar(im, ax=ax[1:], fraction=0.04, pad=0.02)
    cb.set_label("fraction recovered")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")


def tex_number(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}", f"{100 * lo:.1f}", f"{100 * hi:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "gezegen_lc_v4"))
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    per, st = load_logs()
    st = add_gap_edge(st, a.cache)

    out, lines = {}, []

    def stat(key, label, k, n):
        p, lo, hi = pct(k, n)
        out[key] = (k, n, p, lo, hi)
        lines.append(f"{label:58s} {k:4d}/{n:4d} = {p:>5s}%  (68% Wilson {lo}-{hi})")

    snr_ok = per.expected_snr >= SNR_MIN
    n_per = len(per)
    lines.append(f"periodic FLTI: {n_per} injections on {per.tic_id.nunique()} stars "
                 f"(r_star header vs queue rad: max |diff| {np.nanmax(np.abs(per.r_star - per.rad_queue)):.4f} Rsun)")
    stat("PerDet", "BLS detection (fundamental, SDE>=7)", int(per.detected_bls.sum()), n_per)
    lines.append(f"  harmonic-only recoveries: {int(per.recovered_harmonic.sum())}")
    stat("PerVet", "after Stage-1 vetoes", int(per.passed_vetos.sum()), n_per)
    stat("PerSnr", "after vetoes and expected_snr>=7.1", int((per.passed_vetos & snr_ok).sum()), n_per)
    stat("PerHiDet", "expected_snr>=7.1 subset: BLS detection", int((per.detected_bls & snr_ok).sum()), int(snr_ok.sum()))
    stat("PerHiVet", "expected_snr>=7.1 subset: after vetoes", int((per.passed_vetos & snr_ok).sum()), int(snr_ok.sum()))
    lost = per[per.detected_bls & ~per.passed_vetos].veto_status.value_counts()
    lines.append("  detected then vetoed: " + ", ".join(f"{k}={v}" for k, v in lost.items()))
    era_tex = [tex_number("NperLost", int(lost.sum()))] + [
        tex_number(f"NperLost{name}", int(lost.get(status, 0)))
        for name, status in (("Grid", "veto_grid_edge"), ("Eb", "veto_eb"), ("Gap", "veto_gap"))]
    m = per.rp_earth < 2
    stat("PerSmall", "Rp < 2 Re: after vetoes and SNR>=7.1", int((per.passed_vetos & snr_ok & m).sum()), int(m.sum()))
    for lo_, hi_ in zip(RP_BINS[:-1], RP_BINS[1:]):
        m = (per.rp_earth >= lo_) & (per.rp_earth < hi_)
        lines.append(f"  Rp {lo_:g}-{hi_:g} Re: final {int((per.passed_vetos & snr_ok & m).sum())}/{int(m.sum())}")
    m = (per.rp_earth >= 2) & (per.rp_earth < 4) & (per.p_inj < 11)
    stat("PerSubNep", "Rp 2-4 Re, P 0.5-11 d: after vetoes and SNR>=7.1", int((per.passed_vetos & snr_ok & m).sum()), int(m.sum()))

    bright = per.expected_snr >= BRIGHT_SNR
    for key, lo_, hi_ in (("PerTwo", 2, 2), ("PerThree", 3, 3), ("PerFew", 2, 3), ("PerMid", 4, 5), ("PerMany", 6, 10**6)):
        m = bright & per.n_tr_inj.between(lo_, hi_)
        stat(key, f"expected_snr>={BRIGHT_SNR}, {lo_}-{hi_} transits: BLS detection", int((per.detected_bls & m).sum()), int(m.sum()))
    missed = per[bright & per.n_tr_inj.between(2, 3) & ~per.detected_bls]
    era_tex += [tex_number("NperFewMissed", len(missed)),
                tex_number("NperFewSde", int(((missed.sde < SDE_MIN) & ((missed.p_rec / missed.p_inj - 1).abs() < 0.01)).sum()))]
    m = (per.rp_earth >= 8) & (per.p_inj >= 4)
    stat("PerGiant", "Rp 8-22 Re, P 4-11 d: after vetoes and SNR>=7.1", int((per.passed_vetos & snr_ok & m).sum()), int(m.sum()))

    clean = st[st.run_utc != PRE_SAP_FIX_RUN]
    pre = st[st.run_utc == PRE_SAP_FIX_RUN]
    lines.append(f"\nsingle-transit FLTI: {len(st)} injections on {st.tic_id.nunique()} stars; "
                 f"{len(pre)} in the pre-SAP-fix batch ({int((pre.st_status == 'st_sap_missing').sum())} st_sap_missing there, "
                 f"{int((clean.st_status == 'st_sap_missing').sum())} elsewhere)")
    for tag, df in (("St", clean), ("StAll", st)):
        n = len(df)
        lines.append(f"[{tag}] n={n}")
        stat(f"{tag}Det", "  detection", int(df.detected.sum()), n)
        stat(f"{tag}Vet", "  after Stage-1 vetoes (before gap_edge)", int(df.passed_vetos.sum()), n)
        stat(f"{tag}Fin", "  after vetoes and gap_edge rule", int(df.final.sum()), n)
        lines.append(f"  removed by gap_edge: {int((df.passed_vetos & df.gap_edge).sum())}")
    for era, tag, df in (("pre-gap-fix (GAP_DAYS 0.3)", "Pre", clean[clean.run_utc < GAP_FIX_UTC]),
                         ("post-gap-fix (GAP_DAYS 0.15)", "Post", clean[clean.run_utc > GAP_FIX_UTC])):
        era_tex += [tex_number(f"NstEra{tag}", len(df)), tex_number(f"NstEra{tag}Gap", int((df.passed_vetos & df.gap_edge).sum()))]
        lines.append(f"  {era}: vetoes {int(df.passed_vetos.sum())}/{len(df)}, gap_edge removes "
                     f"{int((df.passed_vetos & df.gap_edge).sum())}, final {int(df.final.sum())}/{len(df)}")
    for lo_, hi_ in zip(RP_BINS[:-1], RP_BINS[1:]):
        m = (clean.rp_earth >= lo_) & (clean.rp_earth < hi_)
        lines.append(f"  Rp {lo_:g}-{hi_:g} Re: final {int(clean.final[m].sum())}/{int(m.sum())}")
    m = (clean.rp_earth >= 2) & (clean.rp_earth < 4)
    stat("StSubNep", "Rp 2-4 Re: after vetoes and gap_edge", int(clean.final[m].sum()), int(m.sum()))
    m = (clean.rp_earth >= 4) & (clean.rp_earth < 8)
    stat("StBig", "Rp 4-8 Re: after vetoes and gap_edge", int(clean.final[m].sum()), int(m.sum()))
    dropped = clean[clean.detected & ~clean.passed_vetos].st_status.value_counts()
    era_tex += [tex_number("NstLost", int(dropped.sum())), tex_number("NstLostSes", int(dropped.get("st_ses_low", 0)))]
    lines.append("  detected then vetoed: " + ", ".join(f"{k}={v}" for k, v in dropped.items()))
    print("\n".join(lines))

    tex = ["% generated by scripts/completeness_v4.py; do not edit",
           tex_number("NperInj", f"{n_per:,}".replace(",", "{,}")), tex_number("NperStars", per.tic_id.nunique()),
           tex_number("NperHarm", int(per.recovered_harmonic.sum())), tex_number("NperSnrOk", int(snr_ok.sum())),
           tex_number("NstInj", len(st)), tex_number("NstStars", st.tic_id.nunique()), tex_number("NstPre", len(pre)),
           tex_number("NstClean", len(clean)), tex_number("NstGapRemoved", int((clean.passed_vetos & clean.gap_edge).sum())),
           tex_number("NstAllGapRemoved", int((st.passed_vetos & st.gap_edge).sum()))] + era_tex
    for key, (k, n, p, lo, hi) in out.items():
        tex += [tex_number(f"{key}K", k), tex_number(f"{key}N", n), tex_number(f"{key}Pct", p),
                tex_number(f"{key}Lo", lo), tex_number(f"{key}Hi", hi)]
    os.makedirs(os.path.dirname(TEX), exist_ok=True)
    with open(TEX, "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    figure(per, st, FIG)
    print(f"\n-> {TEX}, {FIG}")


if __name__ == "__main__":
    main()
