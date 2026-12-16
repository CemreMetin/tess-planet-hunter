"""B1 — Cift yonlu harmonik katalog capraz eslestirme.

Yerel onbellek (7 gun): ExoFOP TOI, ExoFOP CTOI, TESS-EB (Prsa+ 2022). Canli koni: VSX + Gaia DR3 NSS.
Ag hatasi asla "eslesme yok" sayilmaz: kaynak status="QUERY_FAILED" ile doner.
"""
import io
import os
import time
import numpy as np
import pandas as pd
import requests
import astropy.units as u
from astropy.coordinates import SkyCoord

CACHE_DIR = os.path.join("data", "catalog_cache")
CACHE_TTL_SEC = 7 * 86400
BTJD_OFFSET = 2457000.0
CONE_NEAR_ARCSEC = 21.0  # 1 TESS pikseli
CONE_FAR_ARCSEC = 150.0  # ~7 piksel: SPOC aperture + PSF kanatlari
HARMONIC_TOL = 0.01
HARMONICS = (1 / 5, 1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4, 5)
VIZIER_SERVERS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.idia.ac.za")

EXOFOP = {
    "toi": "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=pipe",
    "ctoi": "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=pipe",
}


def harmonic_ratio(period, cat_period, tol=HARMONIC_TOL):
    """P_cat / P, {1/5..1/2, 1, 2..5} kumesinden birine %tol icinde ise o orani, degilse None dondurur."""
    if not (np.isfinite(period) and np.isfinite(cat_period)) or period <= 0 or cat_period <= 0:
        return None
    r = cat_period / period
    for h in HARMONICS:
        if abs(r / h - 1.0) < tol:
            return h
    return None


def _cache_path(name):
    return os.path.join(CACHE_DIR, f"{name}.csv")


def _fresh(path):
    return os.path.exists(path) and time.time() - os.path.getmtime(path) < CACHE_TTL_SEC


def load_exofop(name):
    """ExoFOP TOI/CTOI tablosu (pipe). Doner: (DataFrame | None, status). Basarisizsa bayat onbellege duser."""
    path = _cache_path(name)
    if not _fresh(path):
        try:
            r = requests.get(EXOFOP[name], timeout=90)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text), sep="|", dtype=str, keep_default_na=False)
            os.makedirs(CACHE_DIR, exist_ok=True)
            df.to_csv(path, index=False)
        except Exception as e:
            if not os.path.exists(path):
                return None, f"QUERY_FAILED: {type(e).__name__}"
            return pd.read_csv(path, dtype=str, keep_default_na=False), "OK (stale cache)"
    return pd.read_csv(path, dtype=str, keep_default_na=False), "OK"


def _vizier(columns=("**",), row_limit=-1):
    from astroquery.vizier import Vizier
    return [Vizier(columns=list(columns), row_limit=row_limit, vizier_server=s) for s in VIZIER_SERVERS]


def vizier_query(fn):
    """CDS'den baslayip Harvard, sonra IDIA aynasina duser. Doner: (sonuc, status)."""
    errors = []
    for v in _vizier():
        try:
            return fn(v), "OK"
        except Exception as e:
            errors.append(f"{v.VIZIER_SERVER}:{type(e).__name__}")
    return None, "QUERY_FAILED: " + ",".join(errors)


def load_tess_ebs():
    path = _cache_path("tess_ebs")
    if _fresh(path):
        return pd.read_csv(path, dtype={"TIC": str}), "OK"
    res, status = vizier_query(lambda v: v.get_catalogs("J/ApJS/258/16/tess-ebs")[0])
    if res is None:
        return (pd.read_csv(path, dtype={"TIC": str}), "OK (stale cache)") if os.path.exists(path) else (None, status)
    df = res.to_pandas()[["TIC", "RAJ2000", "DEJ2000", "Per", "Morph"]]
    df["TIC"] = df["TIC"].astype(str)
    os.makedirs(CACHE_DIR, exist_ok=True)
    df.to_csv(path, index=False)
    return df, status


def _num(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _coords(ra, dec):
    ra, dec = np.asarray(ra, dtype=str), np.asarray(dec, dtype=str)
    sexa = np.char.find(ra, ":") >= 0
    out_ra, out_dec = np.full(len(ra), np.nan), np.full(len(ra), np.nan)
    if np.any(~sexa):
        out_ra[~sexa] = pd.to_numeric(pd.Series(ra[~sexa]), errors="coerce")
        out_dec[~sexa] = pd.to_numeric(pd.Series(dec[~sexa]), errors="coerce")
    if np.any(sexa):
        c = SkyCoord(ra[sexa], dec[sexa], unit=(u.hourangle, u.deg))
        out_ra[sexa], out_dec[sexa] = c.ra.deg, c.dec.deg
    return out_ra, out_dec


def match_table(df, source, tic, ra, dec, period, tic_col, ra_col, dec_col, per_col, id_col=None, extra_cols=()):
    """Tam TIC esitligi veya 150" koni icindeki satirlar; her biri ayri, harmonik orani ve ayrimiyla."""
    if df is None or len(df) == 0:
        return []
    tics = df[tic_col].astype(str).str.strip().str.lstrip("0").to_numpy()
    rr, dd = _coords(df[ra_col].to_numpy(), df[dec_col].to_numpy())
    box = (np.abs(dd - dec) < CONE_FAR_ARCSEC / 3600 * 1.5) | (tics == str(tic))
    out = []
    target = SkyCoord(ra * u.deg, dec * u.deg)
    for i in np.where(box)[0]:
        sep = target.separation(SkyCoord(rr[i] * u.deg, dd[i] * u.deg)).arcsec if np.isfinite(rr[i]) else np.inf
        same_tic = tics[i] == str(tic)
        if not same_tic and not sep <= CONE_FAR_ARCSEC:
            continue
        p_cat = _num(pd.Series([df[per_col].iloc[i]]))[0]
        out.append({
            "source": source, "id": str(df[id_col].iloc[i]) if id_col else tics[i], "tic": tics[i],
            "same_tic": bool(same_tic), "sep_arcsec": round(float(sep), 2) if np.isfinite(sep) else None,
            "within_21": bool(np.isfinite(sep) and sep <= CONE_NEAR_ARCSEC),
            "period": float(p_cat) if np.isfinite(p_cat) else None, "harmonic": harmonic_ratio(period, p_cat),
            **{c: str(df[c].iloc[i]) for c in extra_cols},
        })
    return out


def _cone_rows(cat, ra, dec, radius_arcsec):
    c = SkyCoord(ra * u.deg, dec * u.deg)

    def q(v):
        # Sutun adiyla istenirse CfA aynasi bazi satirlari (VSX Period, Gaia) sessizce dusuruyor; hepsi istenir
        v.columns = ["**", "+_r"]
        res = v.query_region(c, radius=radius_arcsec * u.arcsec, catalog=cat)
        return [row for t in res.values() for row in t.to_pandas().to_dict("records")]
    return vizier_query(q)


def cross_match(tic, ra, dec, period, has_spoc_dv=None):
    """Tum kaynaklar. Doner: {"matches": [...], "status": {kaynak: OK | QUERY_FAILED: ...}, "has_spoc_dv": ...}."""
    tic = str(tic)
    matches, status = [], {}

    toi, status["exofop_toi"] = load_exofop("toi")
    matches += match_table(toi, "TOI", tic, ra, dec, period, "TIC ID", "RA", "Dec", "Period (days)", "TOI",
                           ("TFOPWG Disposition", "Planet Name", "Depth (ppm)"))
    ctoi, status["exofop_ctoi"] = load_exofop("ctoi")
    matches += match_table(ctoi, "CTOI", tic, ra, dec, period, "TIC ID", "RA", "Dec", "Period (days)", "CTOI",
                           ("TFOPWG Disposition", "User Disposition", "Depth ppm"))
    ebs, status["tess_ebs"] = load_tess_ebs()
    matches += match_table(ebs, "TESS-EB", tic, ra, dec, period, "TIC", "RAJ2000", "DEJ2000", "Per", None, ("Morph",))

    rows, status["vsx"] = _cone_rows("B/vsx/vsx", ra, dec, CONE_FAR_ARCSEC)
    for r in rows or []:
        p = float(r["Period"]) if r.get("Period") is not None and np.isfinite(r["Period"]) else np.nan
        sep = float(r["_r"])  # VizieR _r, sorgu yaricapi biriminde (arcsec)
        matches.append({"source": "VSX", "id": r["Name"], "tic": "", "same_tic": False, "sep_arcsec": round(sep, 2),
                        "within_21": sep <= CONE_NEAR_ARCSEC, "period": p if np.isfinite(p) else None,
                        "harmonic": harmonic_ratio(period, p), "Type": str(r["Type"])})

    rows, status["gaia_nss"] = _cone_rows("I/357", ra, dec, CONE_NEAR_ARCSEC)
    for r in rows or []:
        p = r.get("Per")
        p = float(p) if p is not None and np.isfinite(p) else np.nan
        matches.append({"source": "GaiaDR3-NSS", "id": str(r.get("Source")), "tic": "", "same_tic": False,
                        "sep_arcsec": round(float(r["_r"]), 2), "within_21": True, "period": p if np.isfinite(p) else None,
                        "harmonic": harmonic_ratio(period, p), "Type": str(r.get("NSSmodel", ""))})

    return {"matches": matches, "status": status, "has_spoc_dv": has_spoc_dv}


def summarize(result):
    """Karar girdileri: bilinen gezegen/TOI, EB ya da degisken yildiz harmonik eslesmesi, eksik sorgu."""
    m = result["matches"]
    harm = [x for x in m if x["harmonic"] is not None]
    # VSX "EP" = gecis yapan otegezegen kaydi: degisken yildiz degil, bilinen gezegen
    vsx_planet = [x for x in harm if x["source"] == "VSX" and str(x.get("Type", "")).startswith("EP")]
    return {
        "known_toi": [x["id"] for x in harm if x["source"] in ("TOI", "CTOI") and (x["same_tic"] or x["within_21"])]
        + [f"VSX:{x['id']} (EP)" for x in vsx_planet if x["within_21"]],
        "eb_match": [x["id"] for x in harm if x["source"] in ("TESS-EB", "GaiaDR3-NSS")],
        "variable_match": [f"{x['id']} ({x.get('Type', '')})" for x in harm if x["source"] == "VSX" and x not in vsx_planet],
        "nearby_toi_harmonic": [x["id"] for x in harm if x["source"] in ("TOI", "CTOI") and not (x["same_tic"] or x["within_21"])],
        "query_failed": [k for k, v in result["status"].items() if str(v).startswith("QUERY_FAILED")],
    }
