"""Paper 2 phase-fold figure for the three periodic candidates -> paper2/figures/candidates_fold.{pdf,png}.

Binned folds come from the exported audit files; model curves use the MCMC medians of each audit (fixed quadratic
limb darkening 0.4757, 0.1731 for the two K dwarfs, fitted q1/q2 for TIC 44453747).

Run scripts.paper2_fit_44453747 first: it writes the TIC 44453747 fit.json and fold.npz read here.

python -m scripts.paper2_figures
"""
import json
import os

import numpy as np
import pandas as pd

FIG = os.path.join("paper2", "figures", "candidates_fold.pdf")
K_LD = (0.4757, 0.1731)
# (label, P, RpRs, b, aRs) from docs/results/TIC_*_audit.md "Final parameters"
AUDITED = {375939912: ("TIC 375939912 (S55+S82)", 4.3003942, 0.0264, 0.26, 13.30),
           240488148: ("TIC 240488148 (6 sectors)", 1.5125152, 0.0192, 0.41, 7.51)}


def model(dt, per, rp, b, ars, u):
    import batman
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.inc = 0.0, per, rp, ars, np.degrees(np.arccos(b / ars))
    pm.ecc, pm.w, pm.u, pm.limb_dark = 0.0, 90.0, list(u), "quadratic"
    return batman.TransitModel(pm, dt).light_curve(pm)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "pdf.fonttype": 42})
    panels = []
    for tic, (label, per, rp, b, ars) in AUDITED.items():
        d = pd.read_csv(os.path.join("docs", "results", f"TIC_{tic}_phase_folded.csv"))
        panels.append((label, d.dt_days.values, d.flux_norm.values, d.flux_err.values, (per, rp, b, ars, K_LD)))
    fit = json.load(open(os.path.join("docs", "dossiers", "TIC_44453747", "audit", "fit.json")))
    fold = np.load(os.path.join("docs", "dossiers", "TIC_44453747", "audit", "fold.npz"))
    q1, q2 = fit["q1"][0], fit["q2"][0]
    u = (2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2))
    panels.append(("TIC 44453747 (S17+S57+S84)", fold["x"], fold["f"], fold["e"],
                   (fit["P"][0], fit["RpRs"][0], fit["b"][0], fit["aRs"][0], u)))
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4))
    for a, (label, x, f, e, (per, rp, b, ars, ld)) in zip(ax, panels):
        g = np.linspace(x.min(), x.max(), 600)
        a.errorbar(x * 24, (f - 1) * 1e6, e * 1e6, fmt="o", color="#191919", ms=2.2, elinewidth=0.6)
        a.plot(g * 24, (model(g, per, rp, b, ars, ld) - 1) * 1e6, color="#e8590c", lw=1.3)
        a.set(title=label, xlabel="hours from mid-transit")
        a.grid(alpha=0.25, lw=0.5)
    ax[0].set_ylabel("relative flux (ppm)")
    fig.tight_layout()
    fig.savefig(FIG, bbox_inches="tight")
    fig.savefig(FIG.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print(f"-> {FIG}")


if __name__ == "__main__":
    main()
