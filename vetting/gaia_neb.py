"""B4 — Gaia DR3 astrometri bayraklari ve NEB (yakin tutulan ikili) temizlik tablosu."""
import numpy as np
from vetting.catalogs import CONE_FAR_ARCSEC, CONE_NEAR_ARCSEC, _cone_rows

RUWE_HIGH = 1.4
RUWE_MODERATE = 1.2
IPD_MULTI_STRICT = 2.0
IPD_MULTI_CLEAN = 10.0


def sg1_delta_m(depth_frac):
    """Komsunun gozlenen derinligi tamamen uretebilmesi icin hedeften en fazla bu kadar sonuk olabilir (+0.5 pay).

    %100 tutulan bir komsu derinligi en fazla akisi orani kadar seyreltir: depth = 10^(-0.4 dm).
    """
    return float(-2.5 * np.log10(depth_frac) + 0.5) if depth_frac > 0 else np.inf


def classify_neighbors(neighbors, target_gmag, depth_frac):
    """Her komsuya dm = G_komsu - G_hedef ve SG1 sonucu ekler (yerinde)."""
    dm_max = sg1_delta_m(depth_frac)
    for n in neighbors:
        n["delta_mag"] = round(n["Gmag"] - target_gmag, 3) if np.isfinite(n["Gmag"]) else None
        too_faint = n["delta_mag"] is not None and n["delta_mag"] > dm_max
        n["sg1"] = "Cleared — too faint" if too_faint else "Needs centroid/SG1 check"
    return dm_max


def apply_centroid_clearance(gaia, centroid, n_sigma=3.0):
    """Temiz fark goruntusu merkezi, merkezden offset + 3 sigma'dan uzak her komsuyu kaynak olmaktan cikarir (TFOP mantigi)."""
    if centroid.get("status") != "OK" or centroid.get("offset_flag") or not centroid.get("sigma_arcsec"):
        return None
    radius = centroid["offset_arcsec"] + n_sigma * centroid["sigma_arcsec"]
    for n in gaia["neighbors_150"]:
        if n["sg1"] != "Cleared — too faint" and n["sep_arcsec"] > radius:
            n["sg1"] = f"Cleared — centroid (> {radius:.1f}\")"
    gaia["centroid_exclusion_arcsec"] = round(radius, 2)
    return radius


def astrometry_flags(target):
    flags = []
    ruwe, ipd, nss = target.get("RUWE"), target.get("IPDfmp"), target.get("NSS")
    if ruwe is not None and np.isfinite(ruwe):
        if ruwe >= RUWE_HIGH:
            flags.append(f"RUWE={ruwe:.2f} >= {RUWE_HIGH} (yuksek: coklu sistem olasi)")
        elif ruwe >= RUWE_MODERATE:
            flags.append(f"RUWE={ruwe:.2f} >= {RUWE_MODERATE} (orta)")
    if ipd is not None and np.isfinite(ipd) and ipd > IPD_MULTI_STRICT:
        flags.append(f"ipd_frac_multi_peak={ipd:.0f} > {IPD_MULTI_STRICT:.0f}" + (" (>= 10: cozumlenmemis cift)" if ipd >= IPD_MULTI_CLEAN else ""))
    if nss is not None and np.isfinite(nss) and nss > 0:
        flags.append(f"non_single_star={int(nss)}")
    return flags


def gaia_neb(ra, dec, depth_frac, tmag=None):
    """Doner: {"status", "target", "flags", "dm_sg1", "neighbors_21", "neighbors_150"}."""
    rows, status = _cone_rows("I/355/gaiadr3", ra, dec, CONE_FAR_ARCSEC,
                              ["Source", "RA_ICRS", "DE_ICRS", "Gmag", "RUWE", "IPDfmp", "NSS", "pmRA", "pmDE"])
    out = {"status": status, "target": None, "flags": [], "dm_sg1": sg1_delta_m(depth_frac), "neighbors_21": [], "neighbors_150": []}
    if rows is None:
        return out
    stars = [{"source_id": str(r["Source"]), "ra": float(r["RA_ICRS"]), "dec": float(r["DE_ICRS"]),
              "sep_arcsec": round(float(r["_r"]), 2), "Gmag": float(r["Gmag"]) if r["Gmag"] is not None else np.nan,
              "RUWE": r.get("RUWE"), "IPDfmp": r.get("IPDfmp"), "NSS": r.get("NSS")} for r in rows]
    if not stars:
        out["status"] = "OK (no Gaia sources)"
        return out
    # Hedef: 3" icinde, Tmag'e (G ~ Tmag + 0.5) en yakin parlaklik; yoksa en yakin kaynak
    close = [s for s in stars if s["sep_arcsec"] <= 3.0] or stars
    ref = (tmag + 0.5) if tmag is not None and np.isfinite(tmag) else None
    target = min(close, key=lambda s: abs(s["Gmag"] - ref) if ref is not None and np.isfinite(s["Gmag"]) else s["sep_arcsec"])
    others = sorted((s for s in stars if s is not target), key=lambda s: s["sep_arcsec"])
    classify_neighbors(others, target["Gmag"], depth_frac)
    out.update(target=target, flags=astrometry_flags(target),
               neighbors_21=[s for s in others if s["sep_arcsec"] <= CONE_NEAR_ARCSEC], neighbors_150=others)
    return out
