"""TIC 44453747 (LP 293-20): S17+S57+S84 transit fit for Paper 2 (batman + emcee, stellar-density prior).

Limb darkening is fitted (Kipping 2013 q1, q2 uniform on [0, 1]) rather than fixed: the host is a Teff ~3100 K M dwarf
and the K-dwarf coefficients used for the other candidates do not apply. Each sector is modelled at its own cadence
with supersampling (S17 is 30-min FFI against a ~43-min transit).
Outputs: docs/dossiers/TIC_44453747/audit/{fit.json, fold.npz, chain.npy}, paper2/figures/TIC_44453747_phase_fold.{pdf,png}.

python -m scripts.paper2_fit_44453747
"""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
TIC = 44453747
P0, T00, D0 = 1.1066477, 2854.01372, 0.71 / 24  # joint S57+S84 BLS peak
SOURCES = {17: "TESS-SPOC", 57: "SPOC", 84: "TESS-SPOC"}
HW = 0.12  # fit window half-width, d
OUT = os.path.join("docs", "dossiers", f"TIC_{TIC}", "audit")
FIG = os.path.join("paper2", "figures", f"TIC_{TIC}_phase_fold.pdf")
G = 6.674e-8
RHO_SUN = 1.41


def load():
    import lightkurve as lk
    from wotan import flatten
    X, Y, E, SEC, EXP, files, full = [], [], [], [], {}, {}, []
    for s, author in SOURCES.items():
        lc = lk.search_lightcurve(f"TIC {TIC}", author=author, sector=s)
        lc = lc[np.argmin(lc.exptime.value)].download(quality_bitmask="none")
        files[s] = str(lc.filename)
        t = np.asarray(lc.time.value, float)
        y = np.asarray(lc["pdcsap_flux"].value, float)
        ok = np.isfinite(t) & np.isfinite(y) & (np.asarray(lc.quality.value) == 0)
        t, y = t[ok], y[ok] / np.median(y[ok])
        dt = ((t - T00) / P0 + 0.5) % 1 * P0 - 0.5 * P0
        trend = flatten(t, np.where(np.abs(dt) < D0, np.nan, y), method="biweight", window_length=0.5,
                        break_tolerance=0.3, return_trend=True)[1]
        g = np.isfinite(trend)
        f = y / np.interp(t, t[g], trend[g])
        sd = 1.4826 * np.median(np.abs(f[np.abs(dt) > D0] - 1))
        keep = (np.abs(dt) < HW) & (f < 1 + 5 * sd)
        X.append(t[keep]); Y.append(f[keep]); E.append(np.full(keep.sum(), sd)); SEC.append(np.full(keep.sum(), s))
        EXP[s] = float(np.median(np.diff(t)))
        full.append((t, f, np.full(len(t), s)))
        n_tr = len(np.unique(np.round((t[np.abs(dt) < D0 / 2] - T00) / P0)))
        print(f"S{s} {author}: {n_tr} transits, cadence {EXP[s] * 86400:.0f} s, out-of-transit scatter {sd * 1e6:.0f} ppm", flush=True)
    return [np.concatenate(v) for v in (X, Y, E, SEC)], EXP, files, [np.concatenate(v) for v in zip(*full)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import batman
    import emcee
    from astroquery.mast import Catalogs
    from vetting import multisector as ms
    os.makedirs(OUT, exist_ok=True)
    (t, f, e, sec), EXP, files, (tf, ff, cf) = load()
    c = Catalogs.query_criteria(catalog="Tic", ID=TIC)[0]
    R, M, eR, eM = (float(c[k]) for k in ("rad", "mass", "e_rad", "e_mass"))
    rho_s = M / R ** 3  # solar units
    e_rho = rho_s * max(0.1, np.hypot(eM / M, 3 * eR / R))
    print(f"TIC R*={R}+-{eR} M*={M}+-{eM} rho*={rho_s:.1f}+-{e_rho:.1f} rho_sun ({rho_s * RHO_SUN:.1f} g/cm3)")

    def params(t0, per, rp, ars, b, u):
        pm = batman.TransitParams()
        pm.t0, pm.per, pm.rp, pm.a, pm.inc = t0, per, rp, ars, np.degrees(np.arccos(b / ars))
        pm.ecc, pm.w, pm.u, pm.limb_dark = 0.0, 90.0, list(u), "quadratic"
        return pm

    pm0 = params(T00, P0, 0.055, 12.5, 0.3, (0.3, 0.3))
    models = {s: (sec == s, batman.TransitModel(pm0, t[sec == s], supersample_factor=max(1, int(np.ceil(EXP[s] / (120 / 86400)))),
                                                 exp_time=EXP[s])) for s in SOURCES}

    def unpack(th):
        t0, per, rp, b, ars, lnj, q1, q2 = th
        return t0, per, rp, b, ars, lnj, (2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2))

    def lp(th):
        t0, per, rp, b, ars, lnj, u = unpack(th)
        q1, q2 = th[6], th[7]
        if not (0.01 < rp < 0.3 and 0 <= b < 1 + rp and 3 < ars < 60 and b < ars and -12 < lnj < -4
                and 0 < q1 < 1 and 0 < q2 < 1 and abs(t0 - T00) < 0.03 and abs(per - P0) < 3e-4):
            return -np.inf
        rho = 3 * np.pi * ars ** 3 / (G * (per * 86400) ** 2) / RHO_SUN
        ll = -0.5 * ((rho - rho_s) / e_rho) ** 2
        pm = params(t0, per, rp, ars, b, u)
        for idx, mod in models.values():
            v = e[idx] ** 2 + np.exp(2 * lnj)
            ll += -0.5 * np.sum((f[idx] - mod.light_curve(pm)) ** 2 / v + np.log(v))
        return ll

    ars0 = (G * rho_s * RHO_SUN * (P0 * 86400) ** 2 / (3 * np.pi)) ** (1 / 3)
    rng = np.random.default_rng(1)
    nw = 40
    p0 = np.array([T00, P0, 0.055, 0.3, ars0, -8, 0.4, 0.3]) + np.array([1e-3, 2e-6, 3e-3, 0.1, 0.3, 0.1, 0.05, 0.05]) * rng.standard_normal((nw, 8))
    p0[:, 3] = np.abs(p0[:, 3])
    sam = emcee.EnsembleSampler(nw, 8, lp)
    sam.run_mcmc(p0, 8000, progress=False)
    chain = sam.get_chain(discard=3000, thin=10, flat=True)
    try:
        tau = sam.get_autocorr_time(discard=3000, quiet=True)
    except Exception:
        tau = np.full(8, np.nan)
    np.save(os.path.join(OUT, "chain.npy"), chain)
    t0, per, rp, b, ars, lnj, q1, q2 = chain.T
    inc = np.arccos(b / ars)
    T14 = per / np.pi * np.arcsin(np.clip(np.sqrt(np.clip((1 + rp) ** 2 - b ** 2, 0, None)) / ars / np.sin(inc), 0, 1)) * 24
    pick = rng.choice(len(chain), 500)
    dep = np.array([1 - batman.TransitModel(p := params(0, per[k], rp[k], ars[k], b[k], unpack(chain[k])[6]), np.array([0.0])).light_curve(p)[0]
                    for k in pick])
    rp_re = rp * (R + eR * rng.standard_normal(len(rp))) * 109.076
    rho = 3 * np.pi * ars ** 3 / (G * (per * 86400) ** 2)
    out = {}
    for name, x, fmt in (("T0_BTJD", t0, ".5f"), ("P", per, ".7f"), ("RpRs", rp, ".4f"), ("b", b, ".2f"), ("aRs", ars, ".2f"),
                         ("rho_cgs", rho, ".1f"), ("T14_h", T14, ".3f"), ("Rp_Re", rp_re, ".2f"), ("depth_ppm", dep * 1e6, ".0f"),
                         ("q1", q1, ".2f"), ("q2", q2, ".2f")):
        lo, me, hi = np.percentile(x, [16, 50, 84])
        out[name] = [float(me), float(hi - me), float(me - lo)]
        print(f"FIT {name} {me:{fmt}} +{hi - me:{fmt}} -{me - lo:{fmt}}")
    print(f"FIT acceptance {sam.acceptance_fraction.mean():.2f}, max autocorr {np.nanmax(tau):.0f} steps (chain 8000)")
    out["T0_BJD"] = [out["T0_BTJD"][0] + 2457000] + out["T0_BTJD"][1:]
    out["autocorr_max"] = float(np.nanmax(tau))
    out["n_samples"] = int(len(chain))

    # odd/even, secondary from the full detrended light curve (same box estimator as the multisector gate)
    Pf, Tf, Dh = out["P"][0], out["T0_BTJD"][0], out["T14_h"][0] / 24

    def wmean(rows):
        a = np.array([(r["depth_ppm"], r["err_ppm"]) for r in rows if r["err_ppm"] > 0])
        w = 1 / a[:, 1] ** 2
        return float(np.sum(w * a[:, 0]) / w.sum()), float(1 / np.sqrt(w.sum()))
    sector_rows = ms.sector_depths(tf, ff, cf, Pf, Tf, Dh)
    out["sector_depths"] = {int(r["sector"]): [round(r["depth_ppm"]), round(r["err_ppm"])] for r in sector_rows}
    out["secondary_ppm"] = wmean(ms.sector_depths(tf, ff, cf, Pf, Tf + 0.5 * Pf, Dh))
    out["odd_ppm"] = wmean(ms.sector_depths(tf, ff, cf, 2 * Pf, Tf, Dh))
    out["even_ppm"] = wmean(ms.sector_depths(tf, ff, cf, 2 * Pf, Tf + Pf, Dh))
    oe = abs(out["odd_ppm"][0] - out["even_ppm"][0]) / np.hypot(out["odd_ppm"][1], out["even_ppm"][1])
    out["odd_even_sigma"] = float(oe)
    print(f"sector depths {out['sector_depths']} | secondary {out['secondary_ppm'][0]:.0f}+-{out['secondary_ppm'][1]:.0f} | "
          f"odd {out['odd_ppm'][0]:.0f}+-{out['odd_ppm'][1]:.0f} even {out['even_ppm'][0]:.0f}+-{out['even_ppm'][1]:.0f} ({oe:.2f} sigma)")

    x = ((t - Tf + 0.5 * Pf) % Pf) - 0.5 * Pf
    bins = np.arange(-HW, HW + 1e-9, 6 / 1440)
    ix = np.digitize(x, bins)
    xb, fb, eb = (np.array(v) for v in zip(*[(x[k].mean(), np.average(f[k], weights=1 / e[k] ** 2), 1 / np.sqrt(np.sum(1 / e[k] ** 2)))
                                            for k in (ix == i for i in np.unique(ix)) if k.sum() >= 2]))
    np.savez(os.path.join(OUT, "fold.npz"), x=xb, f=fb, e=eb)
    med = np.median(chain, axis=0)
    out.update(files=files, depth=float(np.median(dep)), period=Pf, t0=Tf)
    with open(os.path.join(OUT, "fit.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    figure(t, f, e, sec, x, xb, fb, eb, med, unpack, params, EXP, Pf, tf, ff, Tf, Dh)
    print(f"-> {OUT}/fit.json, {FIG}")


def figure(t, f, e, sec, x, xb, fb, eb, med, unpack, params, EXP, Pf, tf, ff, Tf, Dh):
    import batman
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "pdf.fonttype": 42})
    t0, per, rp, b, ars, lnj, u = unpack(med)
    grid = np.linspace(-HW, HW, 800)
    pm = params(0, per, rp, ars, b, u)
    model = batman.TransitModel(pm, grid, supersample_factor=3, exp_time=120 / 86400).light_curve(pm)
    fig, ax = plt.subplots(3, 1, figsize=(3.5, 5.2), gridspec_kw={"height_ratios": [2.2, 0.8, 1.4]})
    ax[0].plot(x * 24, (f - 1) * 1e3, ".", color="#c9c9c9", ms=1.2, zorder=0)
    ax[0].errorbar(xb * 24, (fb - 1) * 1e3, eb * 1e3, fmt="o", color="#191919", ms=2.5, elinewidth=0.6, zorder=2)
    ax[0].plot(grid * 24, (model - 1) * 1e3, color="#e8590c", lw=1.4, zorder=3)
    ax[0].set(ylabel="relative flux (ppt)", xlim=(-HW * 24, HW * 24), ylim=(-9, 5))
    ax[0].set_title(f"TIC 44453747, S17+S57+S84, P = {Pf:.6f} d", fontsize=8)
    mb = np.interp(xb, grid, model)
    ax[1].errorbar(xb * 24, (fb - mb) * 1e6, eb * 1e6, fmt="o", color="#191919", ms=2.5, elinewidth=0.6)
    ax[1].axhline(0, color="#e8590c", lw=1)
    ax[1].set(xlabel="hours from mid-transit", ylabel="resid. (ppm)", xlim=(-HW * 24, HW * 24))
    ph = ((tf - Tf) / Pf) % 1
    hb = np.linspace(0, 1, 51)
    j = np.digitize(ph, hb)
    mids = [(hb[i - 1] + hb[i]) / 2 for i in np.unique(j) if i < len(hb)]
    val = [(np.mean(ff[j == i]) - 1) * 1e6 for i in np.unique(j) if i < len(hb)]
    err = [np.std(ff[j == i]) / np.sqrt((j == i).sum()) * 1e6 for i in np.unique(j) if i < len(hb)]
    ax[2].errorbar(mids, val, err, fmt="o", color="#191919", ms=2.5, elinewidth=0.6)
    ax[2].axvline(0.5, color="#257de0", lw=0.8, ls=":")
    ax[2].set(xlabel="orbital phase", ylabel="flux (ppm)")
    for a in ax:
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight")
    fig.savefig(FIG.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
