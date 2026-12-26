"""TIC 44453747: five TRICERATOPS v1.1.0 runs on the MCMC phase fold (same setup as TIC 375939912 / 240488148).

TRICERATOPS pins scipy<1.14 and pytransit 2.2, so it runs in its own venv, not the project venv:
  <trivenv>/Scripts/python -m scripts.paper2_tri_44453747
Reads docs/dossiers/TIC_44453747/audit/{fit.json, fold.npz}; writes tri.json there.
"""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
TIC = 44453747
AUDIT = os.path.join("docs", "dossiers", f"TIC_{TIC}", "audit")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from astropy.io import fits
    import triceratops.triceratops as tr
    fit = json.load(open(os.path.join(AUDIT, "fit.json")))
    fold = np.load(os.path.join(AUDIT, "fold.npz"))
    secs = sorted(int(k) for k in fit["files"])
    aps = []
    for s in secs:
        h = fits.open(fit["files"][str(s)])[2]
        rr, cc = np.where((h.data & 2) > 0)
        aps.append(np.array([[h.header["CRVAL1P"] + c, h.header["CRVAL2P"] + r] for r, c in zip(rr, cc)]))
    target = tr.target(ID=TIC, sectors=np.array(secs), search_radius=10)
    target.calc_depths(tdepth=fit["depth"], all_ap_pixels=aps)
    print(f"apertures {[len(a) for a in aps]} px, depth {fit['depth'] * 1e6:.0f} ppm, P {fit['period']:.7f}")
    need = target.stars[target.stars.tdepth > 0]
    print("stars needing a dip: " + "; ".join(f"{r.ID} {r['sep (arcsec)']:.1f} arcsec {100 * r.tdepth:.2f} %" for _, r in need.iterrows()))
    res = []
    for k in range(5):
        target.calc_probs(time=fold["x"], flux_0=fold["f"], flux_err_0=float(np.mean(fold["e"])), P_orb=fit["period"],
                          parallel=False, verbose=0)
        p = target.probs.groupby("scenario").prob.sum()
        res.append(dict(FPP=float(target.FPP), NFPP=float(target.NFPP), probs={s: float(v) for s, v in p.items()}))
        print(f"run {k}: FPP={target.FPP:.4g} NFPP={target.NFPP:.4g}", flush=True)
    F = np.array([r["FPP"] for r in res])
    N = np.array([r["NFPP"] for r in res])
    sc = sorted(res[0]["probs"], key=lambda s: -np.mean([r["probs"].get(s, 0) for r in res]))
    print(f"RESULT FPP {F.mean():.4f} +- {F.std():.4f} | NFPP {N.mean():.5f} +- {N.std():.5f}")
    print("scenarios " + "; ".join(f"{s} {np.mean([r['probs'].get(s, 0) for r in res]):.4g}" for s in sc[:8]))
    json.dump(dict(runs=res, FPP=[F.mean(), F.std()], NFPP=[N.mean(), N.std()]), open(os.path.join(AUDIT, "tri.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
