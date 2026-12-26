"""TIC 44453747: TESS_PRF difference-image source test on S17, S57 and S84 TESSCut cubes, with injection calibration.

Method as for TIC 375939912 / 240488148 (stacked in-minus-out difference image, a * PRF + c fitted per hypothesis,
chi2 scaled by max(chi2_min/dof, 1) per sector, summed over sectors), with two changes for this star:
  - positions are Gaia DR3 propagated with proper motion to each sector's mid-time (the target moves 0.57 arcsec/yr;
    its TIC J2000 position is 9 arcsec from its 2016 Gaia position);
  - the in-transit window is +-(T14 + cadence)/2, so the 30-min S17 cube keeps its in-transit cadences.
Calibration: the measured target amplitude is injected at 10 fake phases into the transit-masked cube, and the same
statistics are recomputed; the real-signal dchi2 is compared with that spread.
Outputs: docs/dossiers/TIC_44453747/audit/prf.json, paper2/figures/TIC_44453747_prf.{pdf,png}

python -m scripts.paper2_prf_44453747
"""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
TIC = 44453747
SECTORS = [17, 57, 84]
AUDIT = os.path.join("docs", "dossiers", f"TIC_{TIC}", "audit")
FIG = os.path.join("paper2", "figures", f"TIC_{TIC}_prf.pdf")
GRID = np.arange(-90, 90.1, 3.0)  # arcsec east / north of the target
NPIX, DOF = 11, 11 * 11 - 2
PHI = np.linspace(0.2, 0.8, 10)


def gaia_field(ra, dec, radius=150):
    from astroquery.vizier import Vizier
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from vetting.catalogs import VIZIER_SERVERS
    for host in VIZIER_SERVERS:
        try:
            v = Vizier(columns=["Source", "RA_ICRS", "DE_ICRS", "pmRA", "pmDE", "Gmag"], row_limit=-1, vizier_server=host)
            tab = v.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius * u.arcsec, catalog="I/355/gaiadr3")[0]
            tab["Source"] = tab["Source"].astype(str)  # 19-digit ids lose precision as float64
            tab = tab.to_pandas()
            return tab[np.isfinite(tab.Gmag)].reset_index(drop=True)
        except Exception as ex:
            print(f"Gaia via {host}: {type(ex).__name__}", flush=True)
    raise RuntimeError("Gaia DR3 query failed on every mirror")


def at_epoch(tab, btjd):
    """RA/Dec (deg) of every Gaia source at BTJD, linear proper motion from J2016.0."""
    dt = (btjd + 2457000 - 2457389.0) / 365.25
    pmra, pmde = np.nan_to_num(tab.pmRA.values), np.nan_to_num(tab.pmDE.values)
    dec = tab.DE_ICRS.values + pmde * dt / 3.6e6
    ra = tab.RA_ICRS.values + pmra * dt / 3.6e6 / np.cos(np.radians(tab.DE_ICRS.values))
    return ra, dec


def diff_image(t, F, P, t0, D):
    cad = np.median(np.diff(t))
    win = 0.5 * (D + cad)
    diffs, outs = [], []
    for n in range(int(np.floor((t.min() - t0) / P)), int(np.ceil((t.max() - t0) / P)) + 1):
        tc = t0 + n * P
        i = np.abs(t - tc) < win
        o = (np.abs(t - tc) > win + 0.5 * D) & (np.abs(t - tc) < win + 0.5 * D + 0.15)
        if i.sum() < 1 or o.sum() < 4 or (t[o] < tc).sum() < 2 or (t[o] > tc).sum() < 2:
            continue
        X = np.vstack([np.ones(o.sum()), t[o] - tc]).T
        coef = np.linalg.lstsq(X, F[o].reshape(o.sum(), -1), rcond=None)[0]
        diffs.append(-(F[i].reshape(i.sum(), -1) - coef[0] - np.outer(t[i] - tc, coef[1])).mean(0))
        outs.append(coef[0])
    d = np.array(diffs)
    return (d.mean(0).reshape(NPIX, NPIX), (d.std(0, ddof=1) / np.sqrt(len(d))).reshape(NPIX, NPIX),
            np.mean(outs, 0).reshape(NPIX, NPIX), len(d))


def fit_one(prf, img, err, col, row):
    """img = a * PRF(col, row) + c with a >= 0 -> (chi2, a, model)."""
    from scipy.optimize import lsq_linear
    m = prf.locate(col, row, (NPIX, NPIX))
    X = np.vstack([m.ravel(), np.ones(NPIX * NPIX)]).T / err.ravel()[:, None]
    r = lsq_linear(X, (img / err).ravel(), bounds=([0, -np.inf], [np.inf, np.inf]))
    return float(np.sum((X @ r.x - (img / err).ravel()) ** 2)), float(r.x[0]), r.x[0] * m + r.x[1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import lightkurve as lk
    from scipy.optimize import lsq_linear, minimize
    from PRF import TESS_PRF
    fit = json.load(open(os.path.join(AUDIT, "fit.json")))
    P, t0, D, depth = fit["P"][0], fit["T0_BTJD"][0], fit["T14_h"][0] / 24, fit["depth"]
    dm_max = -2.5 * np.log10(depth)
    from astroquery.mast import Catalogs
    c = Catalogs.query_criteria(catalog="Tic", ID=TIC)[0]
    gaia = gaia_field(float(c["ra"]), float(c["dec"]))
    gaia["sep_tic"] = np.hypot((gaia.RA_ICRS - float(c["ra"])) * np.cos(np.radians(float(c["dec"]))), gaia.DE_ICRS - float(c["dec"])) * 3600
    it = int(np.argmin(np.abs(gaia.Gmag - 14.85) + gaia.sep_tic / 5))  # LP 293-20, Gaia DR3 2859083622514903296
    gt = gaia.iloc[it]
    assert str(int(gt.Source)) == "2859083622514903296", gt.Source
    print(f"P={P:.7f} T0={t0:.5f} T14={D * 24:.2f} h depth {depth * 1e6:.0f} ppm dm_max {dm_max:.2f}; "
          f"target G={gt.Gmag:.2f}, Gaia J2016 {gt.sep_tic:.1f} arcsec from TIC J2000", flush=True)
    nb = gaia[(gaia.index != it) & (gaia.Gmag - gt.Gmag <= dm_max)]
    total = np.zeros((len(GRID), len(GRID)))
    inj_tot = np.zeros((len(PHI), len(GRID), len(GRID)))
    dchi = {int(s): 0.0 for s in nb.Source}
    need = {k: [] for k in dchi}
    per_sector = {}
    for s in SECTORS:
        tpf = lk.search_tesscut(f"TIC {TIC}", sector=s)[0].download(cutout_size=NPIX, quality_bitmask="default")
        t = tpf.time.value
        F = np.asarray(tpf.flux.value, float)
        ok = np.isfinite(t) & np.isfinite(F).all(axis=(1, 2))
        t, F = t[ok], F[ok]
        F = F - np.percentile(F.reshape(len(F), -1), 20, axis=1)[:, None, None]
        ra, dec = at_epoch(gaia, float(np.median(t)))
        cosd = np.cos(np.radians(dec[it]))
        E, N = (ra - ra[it]) * cosd * 3600, (dec - dec[it]) * 3600
        px = lambda e, n: tpf.wcs.all_world2pix([[ra[it] + e / 3600 / cosd, dec[it] + n / 3600]], 0)[0]
        col, row = px(0, 0)
        prf = TESS_PRF(tpf.camera, tpf.ccd, s, tpf.column + col, tpf.row + row)
        img, err, oot, nep = diff_image(t, F, P, t0, D)
        scene = [(E[k], N[k], gaia.Gmag[k]) for k in np.argsort(gaia.Gmag.values) if gaia.Gmag[k] < gt.Gmag + 6][:30]
        pos = np.array([px(e, n) for e, n, _ in scene])
        pos = pos[np.all((pos > -1.5) & (pos < NPIX + 0.5), axis=1)]
        yy, xx = np.mgrid[0:NPIX, 0:NPIX]

        def scene_fit(sh):
            A = np.array([prf.locate(x + sh[0], y + sh[1], (NPIX, NPIX)).ravel() for x, y in pos] + [np.ones(NPIX * NPIX), xx.ravel(), yy.ravel()]).T
            r = lsq_linear(A, oot.ravel(), bounds=([0] * len(pos) + [-np.inf] * 3, np.inf))
            return A @ r.x
        sh = minimize(lambda z: np.sum((scene_fit(z) - oot.ravel()) ** 2) if np.abs(z).max() < 0.8 else 1e30, [0.0, 0.0],
                      method="Nelder-Mead", options={"xatol": 0.005, "initial_simplex": [[0, 0], [0.2, 0], [0, 0.2]]}).x
        flux_t = fit_one(prf, oot, np.ones_like(oot), col + sh[0], row + sh[1])[1]
        cells = [[px(e, n) + sh for e in GRID] for n in GRID]

        def chi_map(im, er):
            return np.array([[fit_one(prf, im, er, x, y)[0] for x, y in line] for line in cells])
        chi_t, a_t, mod_t = fit_one(prf, img, err, col + sh[0], row + sh[1])
        cm = chi_map(img, err)
        red = max(cm.min() / DOF, 1.0)
        total += cm / red
        i, j = np.unravel_index(np.argmin(cm), cm.shape)
        snr_img = img / err
        per_sector[s] = dict(n_transits=nep, camera=int(tpf.camera), ccd=int(tpf.ccd), chi2red_target=chi_t / DOF,
                             chi2red_best=cm.min() / DOF, dchi2_target=(chi_t - cm.min()) / red,
                             best_E=float(GRID[j]), best_N=float(GRID[i]), peak_snr=float(np.nanmax(snr_img)),
                             depth_on_target_ppm=a_t / flux_t * 1e6, pointing_shift_px=float(np.hypot(*sh)))
        print(f"S{s}: {nep} transits cam{tpf.camera} ccd{tpf.ccd} | best E {GRID[j]:.0f} N {GRID[i]:.0f} | chi2red target "
              f"{chi_t / DOF:.2f} best {cm.min() / DOF:.2f} | dchi2(target-best) {(chi_t - cm.min()) / red:.1f} | "
              f"depth on target {a_t / flux_t * 1e6:.0f} ppm", flush=True)
        for k, src in zip(nb.index, nb.Source.astype(int)):
            x_, y_ = px(E[k], N[k]) + sh
            chi, a, _ = fit_one(prf, img, err, x_, y_)
            dchi[src] += (chi - chi_t) / red
            need[src].append(a / (flux_t * 10 ** (-0.4 * (gaia.Gmag[k] - gt.Gmag))))
        away = np.abs((t - t0 + P / 2) % P - P / 2) > D
        tt = t[away]
        for k, ph in enumerate(PHI):
            tf = t0 + ph * P
            G = F[away].copy()
            G[np.abs((tt - tf + P / 2) % P - P / 2) < 0.5 * D] -= a_t * prf.locate(col + sh[0], row + sh[1], (NPIX, NPIX))
            im, er, _, _ = diff_image(tt, G, P, tf, D)
            m = chi_map(im, er)
            inj_tot[k] += m / max(m.min() / DOF, 1.0)
        if s == 84:
            img84, err84, col84, row84, E84, N84 = img, err, col + sh[0], row + sh[1], E, N
    mid = len(GRID) // 2
    d = total - total.min()
    i, j = np.unravel_index(np.argmin(total), total.shape)
    EE, NN = np.meshgrid(GRID, GRID)
    inside = d <= 2.30
    r68 = float(np.hypot(EE[inside] - GRID[j], NN[inside] - GRID[i]).max())
    inj_d = [float(m[mid, mid] - m.min()) for m in inj_tot]
    inj_off = [float(np.hypot(*(GRID[list(np.unravel_index(np.argmin(m), m.shape))]))) for m in inj_tot]
    res = dict(per_sector=per_sector, best_E=float(GRID[j]), best_N=float(GRID[i]), best_offset=float(np.hypot(GRID[i], GRID[j])),
               r68=r68, dchi2_target=float(d[mid, mid]), inj_dchi2_target=inj_d, inj_offset=inj_off,
               neighbours=sorted(({"source": k, "sep": float(nb.loc[nb.Source.astype(int) == k, "sep_tic"].iloc[0]),
                                   "G": float(nb.loc[nb.Source.astype(int) == k, "Gmag"].iloc[0]), "dchi2": v,
                                   "eclipse_needed": float(np.median(need[k]))} for k, v in dchi.items()), key=lambda r: r["dchi2"]))
    print(f"COMBINED: best E {GRID[j]:.0f} N {GRID[i]:.0f} ({res['best_offset']:.1f} arcsec), 68% radius {r68:.1f}, "
          f"dchi2 at target {d[mid, mid]:.1f}")
    print("INJECTIONS dchi2 at target: " + " ".join(f"{x:.1f}" for x in inj_d) + " | offsets: " + " ".join(f"{x:.0f}" for x in inj_off))
    for r in res["neighbours"][:10]:
        print(f"  Gaia {r['source']} G={r['G']:.2f} sep {r['sep']:.1f} | dchi2 nb-target {r['dchi2']:.1f} | eclipse needed {100 * r['eclipse_needed']:.1f} %")
    with open(os.path.join(AUDIT, "prf.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    figure(d, img84, err84, col84, row84, E84, N84, nb, gaia, it)
    print(f"-> {AUDIT}/prf.json, {FIG}")


def figure(d, img, err, col, row, E, N, nb, gaia, it):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.0))
    h = ax[0].imshow(img / err, origin="lower", cmap="Blues")
    fig.colorbar(h, ax=ax[0], fraction=0.046, label="difference SNR")
    ax[0].plot(col, row, "*", color="#e8590c", ms=10, label="LP 293-20")
    ax[0].set(title="(a) S84 stacked difference image", xlabel="column (px)", ylabel="row (px)")
    ax[0].legend(frameon=True, fontsize=7, loc="lower left")
    h = ax[1].imshow(np.sqrt(d), origin="lower", extent=[GRID[0], GRID[-1], GRID[0], GRID[-1]], cmap="Blues_r", vmax=10)
    fig.colorbar(h, ax=ax[1], fraction=0.046, label=r"$\sqrt{\Delta\chi^2}$")
    ax[1].contour(GRID, GRID, d, levels=[2.30, 6.18, 11.83], colors="#191919", linewidths=0.7)
    ax[1].plot(0, 0, "*", color="#e8590c", ms=10)
    k = nb.index
    ax[1].plot(E[k], N[k], "o", mfc="none", mec="#191919", ms=5)
    ax[1].set(title="(b) S17+S57+S84 source position", xlabel="east (arcsec)", ylabel="north (arcsec)",
              xlim=(GRID[-1], GRID[0]), ylim=(GRID[0], GRID[-1]))
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight")
    fig.savefig(FIG.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
