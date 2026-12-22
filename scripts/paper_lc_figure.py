"""Paper I, light-curve figure of TIC 65575657: docs/results CSV -> paper/figures/TIC_65575657_6transit_lc.pdf (+ PNG).

python -m scripts.paper_lc_figure
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = os.path.join("docs", "results", "TIC_65575657_6transit_detrended.csv")
OUT = os.path.join("paper", "figures", "TIC_65575657_6transit_lc.pdf")
BIN_H, TOP_H, SMALL_H = 0.25, 5.5, 4.5
C86, C18, CM = "#5b9bd5", "#e8731a", "#c1121f"


def limits(*arrays, pad=0.06):
    v = np.concatenate(arrays)
    return v.min() - pad * np.ptp(v), v.max() + pad * np.ptp(v)


def main():
    d = pd.read_csv(CSV)
    d["ppm"], d["err"], d["mod"] = (d.flux_detrended - 1) * 1e6, d.flux_err * 1e6, (d.model_flux - 1) * 1e6
    d["x"] = d.phase_hours
    s18, s86 = d[d.sector == 18], d[d.sector == 86]

    # smooth curves from the model column: 200-s model against phase, then its 30-min average for Sector 18
    g = np.arange(-TOP_H - 1, TOP_H + 1, 0.01)
    o = s86.sort_values("x")
    m86 = np.interp(g, o.x, o["mod"])
    m18 = np.convolve(m86, np.ones(50) / 50, mode="same")
    m18[np.abs(g) > 2] = 0
    diff = np.abs(np.interp(s18.x, g, m18) - s18["mod"])[np.abs(s18.x) < TOP_H].max()
    print(f"30-min curve vs CSV model: max difference {diff:.0f} ppm")
    assert diff < 100

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "pdf.fonttype": 42, "axes.linewidth": 0.7})
    fig = plt.figure(figsize=(7.1, 7.2))
    top = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.1], hspace=0.07, left=0.105, right=0.985, top=0.925, bottom=0.475)
    low = fig.add_gridspec(2, 3, hspace=0.12, wspace=0.07, left=0.105, right=0.985, top=0.395, bottom=0.065)
    a = fig.add_subplot(top[0])
    b = fig.add_subplot(top[1], sharex=a)

    n, f = d[np.abs(d.x) < TOP_H], {}
    for key, s, c, mk, ms in ((86, s86, C86, "o", 7), (18, s18, C18, "s", 15)):
        s = s[np.abs(s.x) < TOP_H]
        f[key] = a.scatter(s.x, s.ppm, s=ms, c=c, marker=mk, alpha=0.45 if key == 86 else 0.9, lw=0, zorder=2)
        b.scatter(s.x, s.ppm - s["mod"], s=ms, c=c, marker=mk, alpha=0.45 if key == 86 else 0.9, lw=0, zorder=2)
    edges = np.arange(-TOP_H, TOP_H + BIN_H / 2, BIN_H)
    k = np.digitize(n.x, edges)
    rows = []
    for i in np.unique(k):
        q = n[k == i]
        w = 1 / q.err**2
        rows.append((np.average(q.x, weights=w), np.average(q.ppm, weights=w), w.sum() ** -0.5))
    bx, by, be = np.array(rows).T
    f["bin"] = a.errorbar(bx, by, be, fmt="o", ms=4, color="black", elinewidth=0.9, capsize=1.5, zorder=5)
    f["m86"], = a.plot(g, m86, color=CM, lw=1.8, zorder=4)
    f["m18"], = a.plot(g, m18, color=CM, lw=1.2, ls="--", zorder=4)
    a.set(xlim=(-TOP_H, TOP_H), ylim=limits(n.ppm), ylabel="Relative flux (ppm)")
    a.tick_params(labelbottom=False)
    b.axhline(0, color=CM, lw=1)
    b.set(ylim=limits(n.ppm - n["mod"]), ylabel="Residual (ppm)", xlabel=r"Time from $T_{\mathrm{mid}}$ (h)")
    fig.legend([f[86], f[18], f["bin"], f["m86"], f["m18"]],
               ["Sector 86 (200 s)", "Sector 18 (30 min)", "15-min bins", "model, 200 s", "model, 30 min"],
               loc="upper center", bbox_to_anchor=(0.545, 1.0), ncol=5, frameon=False, fontsize=8.5, handletextpad=0.4, handlelength=1.6,
               columnspacing=1.2)

    for r, (s, c, mk, ms, m) in enumerate(((s18, C18, "s", 16, m18), (s86, C86, "o", 8, m86))):
        near = s[np.abs(s.x) < SMALL_H]
        for j, ep in enumerate(sorted(s.epoch.unique())):
            p = fig.add_subplot(low[r, j])
            q = near[near.epoch == ep]
            p.scatter(q.x, q.ppm, s=ms, c=c, marker=mk, alpha=0.9 if r == 0 else 0.6, lw=0)
            p.plot(g, m, color=CM, lw=1.4)
            lo, hi = limits(near.ppm)
            p.set(xlim=(-SMALL_H, SMALL_H), ylim=(lo, hi + 0.2 * (hi - lo)))
            p.text(0.5, 0.965, f"S{int(s.sector.iloc[0])}, E${int(ep)}$, BTJD {q.btjd[q.x.abs().idxmin()] - q.x[q.x.abs().idxmin()] / 24:.2f}",
                   transform=p.transAxes, ha="center", va="top", fontsize=8.5)
            p.tick_params(labelleft=j == 0, labelbottom=r == 1)
            if j == 0:
                p.set_ylabel("Flux (ppm)")
            if r == 1 and j == 1:
                p.set_xlabel(r"Time from $T_{\mathrm{mid}}$ (h)")
    fig.savefig(OUT)
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=200)


if __name__ == "__main__":
    main()
