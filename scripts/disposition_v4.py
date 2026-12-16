"""v4 sample (data/scan_log_v4.csv) -> data/disposition_v4.csv: one fixed rule for every candidate.

Periodic (status == candidate)
  Tier 1: all SPOC / TESS-SPOC sectors combined, narrow BLS around P, P/2, 2P (vetting.multisector.refine_bls);
          SNR = BLS depth / depth error. SNR < SNR_MIN -> FA.
  Tier 2: full dossier (vetting.run_dossier; reused if present) -> EB / NEB / SYS / FP, otherwise PC.
Single transit (st_status == st_candidate), checked in the event sector, first matching rule wins:
  gap_edge   event centre within EDGE_DAYS of a data gap or sector edge (checked first: the level step across a gap
             also looks like a flux bump with a centroid jump)
  asteroid   flux bump + centroid excursion within +-0.5 d of the event (moving object; the dip is a detrend artifact)
  background background excess at the event >= the flux deficit (SAP_BKG over-subtraction can make the dip)
  noise      SES < SES_MIN, inverted-flux SES >= INV_RATIO x SES, or a second event in the sector with SES >= INV_RATIO x SES
  neb        flux-weighted centroid shift > CEN_SIG in event (needs a pixel-level check to confirm)
  pc         none of the above

python -m scripts.disposition_v4
"""
import json
import os
import sys

import numpy as np
import pandas as pd

SCAN_LOG = os.path.join("data", "scan_log_v4.csv")
OUT = os.path.join("data", "disposition_v4.csv")
DOSSIER_DIR = os.path.join("docs", "dossiers")
SNR_MIN = 7.1  # Kepler MES threshold; fixed before the table was built
SES_MIN = 8.0  # pipeline.single_transit.SES_MIN
INV_RATIO = 0.7  # pipeline.single_transit.MULTI_RATIO
EDGE_DAYS = 0.5  # pipeline.single_transit.EDGE_DAYS
GAP_MIN_DAYS = 0.1
BUMP_SIG, CEN_SIG = 5.0, 5.0
OVERRIDES = {  # manual dispositions after a full audit: tic -> (category, reference)
    "65575657": ("PC", "docs/results/TIC_65575657_audit.md"),
    "21099038": ("asteroid", "docs/results/TIC_21099038_tesscut.md"),
    "236757688": ("NEB", "TESSCut S85/S86: 16-18% eclipses on TYC 4433-413-1 (43.9 arcsec; VSX EA; P = 2 x BLS period)"),
}


def periodic_category(snr, verdict):
    """(category, reason) from tier-1 SNR and the dossier verdict dict (None if no dossier)."""
    if not np.isfinite(snr) or snr < SNR_MIN:
        return "FA", f"combined SNR {snr:.1f} < {SNR_MIN}"
    if verdict is None:
        return "PC", "no dossier"
    rej = "; ".join(verdict["reject"])
    if "secondary" in rej or "odd_even" in rej:
        return "EB", rej
    if "merkezi" in rej:  # difference-image centroid offset
        return "NEB", rej
    if "Tek-sektor" in rej:
        return "SYS", rej
    if rej:
        return "FP", rej
    return "PC", "; ".join(verdict["review"])[:200] or verdict["decision"]


def _robust_sigma(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def _local_residual(t, y, t_mid, dur, deg):
    """Residual of y around t_mid against a polynomial fitted to a ring 1-4 durations away."""
    ring = (np.abs(t - t_mid) > dur) & (np.abs(t - t_mid) < 4 * dur) & np.isfinite(y)
    if ring.sum() < deg + 3:
        return np.full(len(t), np.nan), np.nan
    p = np.polyfit(t[ring] - t_mid, y[ring], deg)
    r = y - np.polyval(p, t - t_mid)
    return r, _robust_sigma(r[ring])


def edge_distance(t, t_mid):
    """Days from t_mid to the nearest sector edge or edge of a gap longer than GAP_MIN_DAYS."""
    gaps = np.where(np.diff(t) > GAP_MIN_DAYS)[0]
    edges = np.concatenate([[t.min(), t.max()], t[gaps], t[gaps + 1]])
    return np.min(np.abs(edges - t_mid))


def st_category(t, flux, bkg, c1, c2, t_mid, dur, ses, ses_inv, ses_2nd):
    """(category, reason) for one single-transit event. flux: normalised PDCSAP; bkg: SAP_BKG / median(SAP_FLUX), so a
    background excess and a flux deficit are both fractions of the star's flux; c1, c2: MOM_CENTR columns."""
    edge = edge_distance(t, t_mid)
    if edge < EDGE_DAYS:
        return "gap_edge", f"{edge * 24:.1f} h from a gap or sector edge"
    win = np.abs(t - t_mid) < 0.5
    inn = np.abs(t - t_mid) < dur / 2
    near = win & ~(np.abs(t - t_mid) < dur / 2)
    s = _robust_sigma(flux[win])
    k = max(3, int(round((1 / 24) / np.median(np.diff(t)))))  # 1 h running mean
    sm = np.convolve(np.nan_to_num(flux - np.nanmedian(flux[win])), np.ones(k) / k, mode="same")
    bump = np.nanmax(np.where(near, sm, -np.inf)) / (s / np.sqrt(k))
    cen = max(np.nanmax(np.abs(np.where(near, c - np.nanmedian(c[win]), 0))) / _robust_sigma(c[win]) for c in (c1, c2))
    if bump > BUMP_SIG and cen > BUMP_SIG:
        return "asteroid", f"flux bump {bump:.0f} sigma with centroid excursion {cen:.0f} sigma"
    rb, sb = _local_residual(t, bkg, t_mid, dur, 2)
    rf, _ = _local_residual(t, flux, t_mid, dur, 1)
    excess, deficit = np.nanmean(rb[inn]), -np.nanmean(rf[inn])
    if np.isfinite(excess) and deficit > 0 and excess >= deficit:
        return "background", f"background excess {excess * 1e6:.0f} ppm >= dip {deficit * 1e6:.0f} ppm"
    if ses < SES_MIN or max(ses_inv, ses_2nd) >= INV_RATIO * ses:
        return "noise", f"SES {ses:.1f}, inverted SES {ses_inv:.1f}, second event SES {ses_2nd:.1f}"
    shift = max(abs(np.nanmean(c[inn]) - np.nanmedian(c[near])) / (_robust_sigma(c[near]) / np.sqrt(max(inn.sum(), 1)))
                for c in (c1, c2))
    if shift > CEN_SIG:
        return "neb", f"in-event centroid shift {shift:.1f} sigma (pixel-level check needed)"
    return "pc", f"SES {ses:.1f}, inverted {ses_inv:.1f}, centroid shift {shift:.1f} sigma"


def _verdict(tic):
    path = os.path.join(DOSSIER_DIR, f"TIC_{tic}", "vetting.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["verdict"]
    return None


def periodic_rows(cands):
    from vetting import multisector, run_dossier
    rows = []
    for _, r in cands.iterrows():
        tic, P, t0, dur_h = str(r.tic_id), float(r.period), float(r.t0), float(r.duration_h)
        row = {"tic_id": tic, "kind": "periodic", "sector": int(r.sector), "sde": r.sde, "period": P, "depth_ppm": r.depth_ppm}
        try:
            ms = multisector.load_sectors(tic, P, t0, dur_h / 24)
            best, _ = multisector.refine_bls(ms["time"], ms["flux"], ms["flux_err"], P, dur_h / 24)
            snr = best["snr"]
            row.update(period=best["period"], depth_ppm=best["depth"] * 1e6, n_sectors=len(ms["sectors"]), snr=snr)
        except Exception as ex:
            snr = np.nan
            row["error"] = f"{type(ex).__name__}: {ex}"[:150]
        verdict = _verdict(tic)
        if np.isfinite(snr) and snr >= SNR_MIN and verdict is None:
            verdict = run_dossier.run_one(tic, P, t0, dur_h)[0]["verdict"]
        row["category"], row["reason"] = periodic_category(snr, verdict)
        rows.append(row)
        print(f"{tic} {row['category']} {row['reason'][:90]}", flush=True)
    return rows


def st_rows(cands):
    import lightkurve as lk
    rows = []
    for _, r in cands.iterrows():
        tic, sec = str(r.tic_id), int(r.sector)
        row = {"tic_id": tic, "kind": "single", "sector": sec, "t_mid": r.st_t_mid, "dur_h": r.st_dur_h,
               "depth_ppm": r.st_depth_ppm, "ses": r.st_ses}
        try:
            lc = lk.search_lightcurve(f"TIC {tic}", author="TESS-SPOC", sector=sec)[0].download(quality_bitmask="default")
            ok = np.isfinite(lc.pdcsap_flux.value) & np.isfinite(lc.time.value)
            lc = lc[ok]
            med = np.nanmedian(lc.sap_flux.value)
            row["category"], row["reason"] = st_category(
                lc.time.value, lc.pdcsap_flux.value / np.nanmedian(lc.pdcsap_flux.value), lc.sap_bkg.value / med,
                lc.mom_centr1.value, lc.mom_centr2.value, float(r.st_t_mid), float(r.st_dur_h) / 24, float(r.st_ses), float(r.st_ses_inv), float(r.st_ses_2nd))
        except Exception as ex:
            row["category"], row["reason"] = "error", f"{type(ex).__name__}: {ex}"[:150]
        rows.append(row)
        print(f"{tic} {row['category']} {row['reason'][:90]}", flush=True)
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from astroquery.vizier import Vizier
    Vizier.VIZIER_SERVER = os.environ.get("VIZIER_SERVER", Vizier.VIZIER_SERVER)
    s = pd.read_csv(SCAN_LOG)
    rows = periodic_rows(s[s.status == "candidate"]) + st_rows(s[s.st_status == "st_candidate"])
    df = pd.DataFrame(rows)
    for tic, (cat, ref) in OVERRIDES.items():
        df.loc[df.tic_id == tic, ["category", "reason"]] = [cat, f"manual audit: {ref}"]
    df.to_csv(OUT, index=False)
    print(f"\n{len(s)} stars scanned -> {OUT}\n" + df.groupby(["kind", "category"]).size().to_string())


if __name__ == "__main__":
    main()
