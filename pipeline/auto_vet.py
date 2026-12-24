"""Otomatik TESS gezegen adayi dogrulama (AUTO-VET) boru hatti.

Bulut taramasi (pipeline.worker) sonrasi yeni adaylari 3-durumlu katalog yenilik kontrolu
(NO_MATCH / MATCH / FAILED) ve fiziksel transit testlerinden (odd/even, ikincil tutulma,
Rp <= 2.2 R_J, V/U sekli, min gecis/SNR, Gaia DR3 RUWE + 84" icindeki komsular, centroid) gecirir.

Ciktilar (hafif, git'e uygun):
  auto_vet/QUEUE_STATUS.json
  auto_vet/ANALYSIS.json
  auto_vet/DOSSIER.md
  auto_vet/plots/TIC_<id>.png   (yalnizca READY adaylar icin)

Kullanim:
  python -m pipeline.auto_vet [--dry-run] [--max-candidates 20]
"""
import argparse
import datetime
import json
import os
import re
import urllib.parse

import numpy as np
import pandas as pd
import requests
from scipy.stats import binned_statistic

from pipeline.vetos import shp_metric, _per_transit
from vetting import catalogs, gaia_neb

AUTO_VET_DIR = "auto_vet"
PLOTS_DIR = os.path.join(AUTO_VET_DIR, "plots")
QUEUE_STATUS_PATH = os.path.join(AUTO_VET_DIR, "QUEUE_STATUS.json")
ANALYSIS_PATH = os.path.join(AUTO_VET_DIR, "ANALYSIS.json")
DOSSIER_PATH = os.path.join(AUTO_VET_DIR, "DOSSIER.md")

DEFAULT_BUNDLE_TARGET = 5
DEFAULT_ANNUAL_TARGET = 20

R_JUP_IN_RSUN = 0.10045
R_EARTH_IN_RJUP = 11.209
MAX_PLANET_RJUP = 2.2
MIN_SNR_READY = 7.1
MIN_TRANSITS_READY = 3
MIN_TRANSITS_HOLD = 2
ODD_EVEN_SIGMA_MAX = 3.0
SECONDARY_SIGMA_MAX = 3.0
V_SHAPE_WING_MIN = 0.45
TESS_PIX_ARCSEC = 21.0
FAR_NEIGHBOR_ARCSEC = 4 * TESS_PIX_ARCSEC  # parlak yildizin PSF kanadi aperture'a buradan da sizar
CENTROID_SIGMA_MAX = 3.5
CENTROID_ARCSEC_MAX = 2.5
MAX_VET_RETRIES = 3
SIMBAD_WARNING = "SIMBAD bakilmadi (servis kapali)"
MS_MIN_COMBINED_SNR = 7.1

NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
SIMBAD_TAP_URLS = (
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.harvard.edu/simbad/sim-tap/sync",
)
SIMBAD_EB_OTYPES = ("EB*", "Al*", "bL*", "WU*", "SB*")
SIMBAD_PLANET_OTYPES = ("Pl", "Pl?")
SIMBAD_VAR_OTYPES = ("V*", "dS*", "RR*", "Cep", "Pu*", "LP*", "Mi*")
EXOFOP_OBSNOTES_URL = "https://exofop.ipac.caltech.edu/tess/download_obsnotes.php?output=csv"
EXOFOP_FILELIST_URL = "https://exofop.ipac.caltech.edu/tess/download_filelist.php?id={tic}&output=csv"
EUMEMIC_CSV_URL = "https://raw.githubusercontent.com/eumemic/exoplanets/main/results_public/candidates_allsky.csv"
_RUN_CACHE = {}


# ------------------------------------------------------------------ 3-durumlu katalog kontrolu
def query_nasa_exoplanet_archive(tic, ra=None, dec=None, timeout=30):
    """NASA Exoplanet Archive (pscomppars) TAP sorgusu. Doner: (matches_list | None, status)."""
    tic_clean = str(tic).strip().lstrip("0")
    where = f"tic_id='TIC {tic_clean}'"
    if ra is not None and dec is not None and np.isfinite(ra) and np.isfinite(dec):
        d = 21.0 / 3600.0
        cosd = max(float(np.cos(np.deg2rad(dec))), 0.1)
        where = (
            f"({where}) OR (ra BETWEEN {ra - d / cosd:.6f} AND {ra + d / cosd:.6f} "
            f"AND dec BETWEEN {dec - d:.6f} AND {dec + d:.6f})"
        )
    adql = f"SELECT pl_name, tic_id, pl_orbper, ra, dec FROM pscomppars WHERE {where}"
    try:
        r = requests.get(NASA_TAP_URL, params={"query": adql, "format": "json"}, timeout=timeout)
        r.raise_for_status()
        rows = r.json()
        out = []
        for row in rows:
            out.append({
                "source": "NASA-EA",
                "id": str(row.get("pl_name", "")),
                "tic": str(row.get("tic_id", "")),
                "period": row.get("pl_orbper"),
                "kind": "planet",
            })
        return out, "OK"
    except Exception as e:
        return None, f"QUERY_FAILED: {type(e).__name__}"


def query_simbad_cone(ra, dec, radius_arcsec=21.0, timeout=25):
    """SIMBAD TAP 21" koni sorgusu (CDS -> Harvard ayna). Doner: (matches_list | None, status)."""
    if ra is None or dec is None or not (np.isfinite(ra) and np.isfinite(dec)):
        return None, "QUERY_FAILED: missing_coords"
    deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT main_id, otype, ra, dec FROM basic "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {deg:.6f}))"
    )
    errors = []
    for url in SIMBAD_TAP_URLS:
        try:
            r = requests.get(
                url,
                params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                timeout=timeout,
            )
            r.raise_for_status()
            payload = r.json()
            cols = [m.get("name", "") for m in payload.get("metadata", [])]
            data = payload.get("data", [])
            out = []
            for rec in data:
                row = dict(zip(cols, rec))
                otype = str(row.get("otype", "") or "")
                kind = "star"
                if any(otype.startswith(p) for p in SIMBAD_EB_OTYPES):
                    kind = "eb"
                elif any(otype.startswith(p) for p in SIMBAD_PLANET_OTYPES):
                    kind = "planet"
                elif any(otype.startswith(p) for p in SIMBAD_VAR_OTYPES):
                    kind = "variable"
                if kind != "star":
                    out.append({
                        "source": "SIMBAD",
                        "id": str(row.get("main_id", "")),
                        "otype": otype,
                        "kind": kind,
                    })
            return out, "OK"
        except Exception as e:
            errors.append(f"{urllib.parse.urlparse(url).netloc}:{type(e).__name__}")
    return None, "QUERY_FAILED: " + ",".join(errors)


def _cached_tic_set(key, url, pattern, timeout):
    """Buyuk listeyi kosu basina bir kez indirir; hata da onbellege alinir (her adayda tekrar denenmez)."""
    if key not in _RUN_CACHE:
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            _RUN_CACHE[key] = (set(re.findall(pattern, r.text)), "OK")
        except Exception as e:
            _RUN_CACHE[key] = (None, f"UNKNOWN: {type(e).__name__}")
    return _RUN_CACHE[key]


def query_exofop_prior(tic, timeout=60):
    """ExoFOP-TESS Observing Notes / Files. Doner: (hits | None, 'OK' | 'UNKNOWN: ...'); hata akisi kirmaz."""
    tic = str(tic).strip().lstrip("0")
    hits, status = [], "OK"
    try:
        r = requests.get(EXOFOP_FILELIST_URL.format(tic=tic), timeout=timeout)
        r.raise_for_status()
        lines = [ln for ln in r.text.splitlines() if ln.strip()]
        # Buyuk indirmenin hemen ardindan ExoFOP bazen bos govdeli 200 doner: "dosya yok" sayilmaz
        if not lines:
            status = "UNKNOWN: empty_filelist"
        elif len(lines) > 1:
            hits.append("ExoFOP file")
    except Exception as e:
        status = f"UNKNOWN: {type(e).__name__}"
    # Not uc noktasi id ile suzmuyor: tum notlar (~19 MB) indirilir, TIC ID sutunu taranir
    notes, notes_status = _cached_tic_set("exofop_obsnotes", EXOFOP_OBSNOTES_URL, r"(?m)^\d+,(\d+),", timeout)
    if notes is None:
        status = notes_status
    elif tic in notes:
        hits.append("ExoFOP note")
    return (hits if hits or status == "OK" else None), status


def query_eumemic(tic, timeout=60):
    """eumemic/exoplanets all-sky aday listesi (kosu basina 1 indirme). Doner: (hits | None, status)."""
    tics, status = _cached_tic_set("eumemic", EUMEMIC_CSV_URL, r"(?m)^(\d+),", timeout)
    if tics is None:
        return None, status
    return (["eumemic"] if str(tic).strip().lstrip("0") in tics else []), "OK"


def check_catalog_novelty(tic, ra, dec, period, cross_match_fn=None, nasa_fn=None, simbad_fn=None,
                          exofop_prior_fn=None, eumemic_fn=None):
    """3-durumlu katalog yenilik kontrolu: NO_MATCH | MATCH | FAILED.

    Herhangi bir katalog API'si zaman asimi/hata verirse asla NO_MATCH (temiz) donmez!
    ExoFOP not/dosya ve eumemic kayitlari REJECT sebebi degildir: prior_report=True olarak isaretlenir.
    Istisna SIMBAD: kesintisi adayi durdurmaz, simbad_unchecked=True uyarisi olarak tasinir.
    """
    cross_match_fn = cross_match_fn or catalogs.cross_match
    nasa_fn = nasa_fn or query_nasa_exoplanet_archive
    simbad_fn = simbad_fn or query_simbad_cone
    exofop_prior_fn = exofop_prior_fn or query_exofop_prior
    eumemic_fn = eumemic_fn or query_eumemic

    cat = cross_match_fn(str(tic), ra, dec, period)
    summary = catalogs.summarize(cat)
    sources = dict(cat.get("status", {}))

    nasa_rows, nasa_status = nasa_fn(str(tic), ra, dec)
    sources["nasa_ea"] = nasa_status

    simbad_rows, simbad_status = simbad_fn(ra, dec)
    sources["simbad"] = simbad_status

    matches = []
    match_kind = "none"

    for m in nasa_rows or []:
        matches.append(m)
        match_kind = "planet"

    for item in summary.get("known_toi", []):
        matches.append({"source": "ExoFOP", "id": item, "kind": "planet"})
        if match_kind == "none":
            match_kind = "planet"

    for item in summary.get("eb_match", []):
        matches.append({"source": "EB", "id": item, "kind": "eb"})
        match_kind = "eb"

    for item in summary.get("variable_match", []):
        matches.append({"source": "VSX", "id": item, "kind": "variable"})
        if match_kind == "none":
            match_kind = "variable"

    # Ayni TIC'teki TOI/CTOI, periyodu bos ya da farkli olsa da bilinen kayittir
    for x in cat.get("matches", []):
        if x.get("source") in ("TOI", "CTOI") and x.get("same_tic") and x["id"] not in summary.get("known_toi", []):
            matches.append({"source": "ExoFOP", "id": x["id"], "kind": "planet"})
            if match_kind == "none":
                match_kind = "planet"

    for m in simbad_rows or []:
        matches.append(m)
        if m["kind"] == "eb":
            match_kind = "eb"
        elif m["kind"] == "planet" and match_kind == "none":
            match_kind = "planet"
        elif m["kind"] == "variable" and match_kind == "none":
            match_kind = "variable"

    prior_sources = []
    for key, fn in (("exofop_prior", exofop_prior_fn), ("eumemic", eumemic_fn)):
        hits, status = fn(str(tic))
        sources[key] = status  # UNKNOWN yumusak uyaridir, FAILED sayilmaz
        prior_sources += hits or []

    simbad_unchecked = str(simbad_status).startswith("QUERY_FAILED")
    failed_sources = [k for k, v in sources.items() if k != "simbad" and str(v).startswith("QUERY_FAILED")]

    if matches:
        state = "MATCH"
    elif failed_sources:
        state = "FAILED"
    else:
        state = "NO_MATCH"

    return {
        "state": state,
        "match_kind": match_kind,
        "matches": matches,
        "failed_sources": failed_sources,
        "simbad_unchecked": simbad_unchecked,
        "sources": sources,
        "prior_report": bool(prior_sources),
        "prior_sources": prior_sources,
    }


# ------------------------------------------------------------------ Fiziksel transit dogrulamasi
def vet_lightcurve_physics(
    time,
    flux,
    period,
    t0,
    duration_d,
    r_star,
    centroid_x=None,
    centroid_y=None,
):
    """Odd/even, ikincil tutulma, Rp, V-vs-U sekli, SNR, gecis sayisi ve centroid metrikleri."""
    t = np.asarray(time, dtype=np.float64)
    f = np.asarray(flux, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(f)
    t, f = t[valid], f[valid]

    phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
    half_dur_phase = (duration_d / 2.0) / period
    in_tr = np.abs(phase) < half_dur_phase
    sec_mask = np.abs(np.abs(phase) - 0.5) < half_dur_phase
    out_mask = (np.abs(phase) > 2.0 * half_dur_phase) & (~sec_mask)

    if np.sum(in_tr) < 3 or np.sum(out_mask) < 20:
        return {"ok": False, "reason": "Yetersiz gecis ici/disi veri"}

    baseline = float(np.median(f[out_mask]))
    sigma = 1.4826 * float(np.median(np.abs(f[out_mask] - baseline)))
    if not (np.isfinite(sigma) and sigma > 0):
        return {"ok": False, "reason": "Gecersiz gurultu olcumu"}

    mid_times, depths, errs = _per_transit(t, f, period, t0, duration_d, baseline, sigma)
    n_transits = int(len(depths))

    depth = float(baseline - np.median(f[in_tr]))
    depth_err = float(sigma / np.sqrt(max(int(np.sum(in_tr)), 1)))
    snr = float(depth / depth_err) if depth_err > 0 else 0.0

    # Odd vs Even
    transit_num = np.round((t - t0) / period).astype(np.int64)
    odd_mask = (transit_num % 2 != 0) & in_tr
    even_mask = (transit_num % 2 == 0) & in_tr
    if np.sum(odd_mask) >= 3 and np.sum(even_mask) >= 3:
        d_odd = baseline - float(np.median(f[odd_mask]))
        d_even = baseline - float(np.median(f[even_mask]))
        e_odd = max(float(np.std(f[odd_mask])), sigma * 0.5) / np.sqrt(np.sum(odd_mask))
        e_even = max(float(np.std(f[even_mask])), sigma * 0.5) / np.sqrt(np.sum(even_mask))
        denom = float(np.hypot(e_odd, e_even))
        odd_even_sigma = abs(d_odd - d_even) / denom if denom > 0 else 0.0
    else:
        odd_even_sigma = float("nan")

    # Secondary eclipse at phi = 0.5
    if np.sum(sec_mask) >= 3:
        d_sec = baseline - float(np.median(f[sec_mask]))
        e_sec = max(float(np.std(f[sec_mask])), sigma * 0.5) / np.sqrt(np.sum(sec_mask))
        secondary_sigma = float(d_sec / e_sec) if e_sec > 0 else 0.0
        secondary_ratio = float(d_sec / depth) if depth > 0 else 0.0
    else:
        secondary_sigma = 0.0
        secondary_ratio = 0.0

    # V-shape (grazing) vs U-shape: kanat derinligi / merkez derinligi orani
    core_mask = np.abs(phase) < 0.25 * half_dur_phase * 2.0
    wing_mask = in_tr & (~core_mask)
    if np.sum(core_mask) >= 3 and np.sum(wing_mask) >= 3:
        d_core = baseline - float(np.median(f[core_mask]))
        d_wing = baseline - float(np.median(f[wing_mask]))
        v_shape_ratio = float(d_wing / d_core) if d_core > 0 else 0.0
    else:
        v_shape_ratio = 1.0  # yetersiz noktada ceza verme

    shp = float(shp_metric(t, f, period, t0, duration_d, baseline))
    r_star_val = float(r_star) if (r_star is not None and np.isfinite(r_star) and r_star > 0) else 1.0
    rp_rjup = (r_star_val * np.sqrt(max(depth, 0.0))) / R_JUP_IN_RSUN
    rp_rearth = rp_rjup * R_EARTH_IN_RJUP

    # Flux-weighted MOM_CENTR1/2 centroid shift (varsa)
    centroid_offset_arcsec = float("nan")
    centroid_sigma = float("nan")
    if centroid_x is not None and centroid_y is not None:
        cx = np.asarray(centroid_x, dtype=np.float64)[valid]
        cy = np.asarray(centroid_y, dtype=np.float64)[valid]
        ok_c = np.isfinite(cx) & np.isfinite(cy)
        c_in = in_tr & ok_c
        c_out = out_mask & ok_c
        if np.sum(c_in) >= 5 and np.sum(c_out) >= 20:
            dx = float(np.median(cx[c_in]) - np.median(cx[c_out]))
            dy = float(np.median(cy[c_in]) - np.median(cy[c_out]))
            sx = 1.4826 * float(np.median(np.abs(cx[c_out] - np.median(cx[c_out])))) / np.sqrt(np.sum(c_in))
            sy = 1.4826 * float(np.median(np.abs(cy[c_out] - np.median(cy[c_out])))) / np.sqrt(np.sum(c_in))
            off_pix = float(np.hypot(dx, dy))
            err_pix = float(np.hypot(sx, sy))
            centroid_offset_arcsec = round(off_pix * TESS_PIX_ARCSEC, 2)
            centroid_sigma = round(off_pix / err_pix, 2) if err_pix > 0 else 0.0

    # Kaba periyot belirsizligi: sure / (SNR * N_epok_araligi)
    span_cycles = max((float(t.max() - t.min())) / period, 1.0)
    period_err = float(duration_d / (max(snr, 1.0) * span_cycles))

    return {
        "ok": True,
        "depth_ppm": round(depth * 1e6, 1),
        "depth_err_ppm": round(depth_err * 1e6, 1),
        "snr": round(snr, 2),
        "n_transits": n_transits,
        "odd_even_sigma": round(odd_even_sigma, 2) if np.isfinite(odd_even_sigma) else None,
        "secondary_sigma": round(secondary_sigma, 2),
        "secondary_ratio": round(secondary_ratio, 2),
        "v_shape_ratio": round(v_shape_ratio, 2),
        "shp": round(shp, 3),
        "r_star_rsun": round(r_star_val, 3),
        "rp_rjup": round(float(rp_rjup), 3),
        "rp_rearth": round(float(rp_rearth), 2),
        "period_err": round(period_err, 6),
        "centroid_offset_arcsec": centroid_offset_arcsec if np.isfinite(centroid_offset_arcsec) else None,
        "centroid_sigma": centroid_sigma if np.isfinite(centroid_sigma) else None,
    }


def classify_candidate(catalog, physics, gaia):
    """READY | HOLD | REJECT | EB_BYPRODUCT | FAILED ve gerekceler listesi dondurur."""
    if catalog.get("state") == "FAILED":
        return "FAILED", [f"Katalog API hatasi (atlandi): {', '.join(catalog.get('failed_sources', []))}"]

    if gaia is None or str(gaia.get("status", "")).startswith("QUERY_FAILED"):
        return "FAILED", [f"Gaia DR3 sorgusu basarisiz: {(gaia or {}).get('status', 'missing')}"]

    if not physics.get("ok"):
        return "REJECT", [physics.get("reason", "Gecersiz isik egrisi")]

    # EB_BYPRODUCT (fiziksel veya katalog kaynakli orten ikili)
    eb_reasons = []
    if physics["rp_rjup"] > MAX_PLANET_RJUP:
        eb_reasons.append(f"Rp={physics['rp_rjup']:.2f} R_J > {MAX_PLANET_RJUP} R_J (yildiz/BD boyutu)")
    oe = physics.get("odd_even_sigma")
    if oe is not None and oe > ODD_EVEN_SIGMA_MAX:
        eb_reasons.append(f"Odd/Even={oe:.2f} sigma > {ODD_EVEN_SIGMA_MAX} (2P EB)")
    if physics["secondary_sigma"] > SECONDARY_SIGMA_MAX and (
        physics["secondary_ratio"] > 0.35 or physics["secondary_sigma"] > 4.0
    ):
        eb_reasons.append(f"Ikincil tutulma={physics['secondary_sigma']:.2f} sigma (phi=0.5)")
    if catalog.get("state") == "MATCH" and catalog.get("match_kind") == "eb":
        ids = ", ".join(m["id"] for m in catalog["matches"] if m.get("kind") == "eb")
        eb_reasons.append(f"Katalog EB eslesmesi: {ids}")
    if eb_reasons:
        return "EB_BYPRODUCT", eb_reasons

    # Bilinen gezegen / TOI / CTOI / degisken eslesmesi
    if catalog.get("state") == "MATCH":
        ids = ", ".join(f"{m['source']}:{m['id']}" for m in catalog["matches"][:3])
        return "REJECT", [f"Bilinen katalog kaydi: {ids}"]

    # Centroid NEB veya dusuk SNR / yetersiz gecis / bozuk sekil
    reject_reasons = []
    csig, coff = physics.get("centroid_sigma"), physics.get("centroid_offset_arcsec")
    if csig is not None and coff is not None and csig > CENTROID_SIGMA_MAX and coff > CENTROID_ARCSEC_MAX:
        reject_reasons.append(f"Centroid kaymasi {coff:.1f}\" ({csig:.1f} sigma, NEB)")
    if physics["snr"] < MIN_SNR_READY:
        reject_reasons.append(f"Dusuk SNR ({physics['snr']:.2f} < {MIN_SNR_READY})")
    if physics["n_transits"] < MIN_TRANSITS_HOLD:
        reject_reasons.append(f"Yetersiz gecis sayisi ({physics['n_transits']} < {MIN_TRANSITS_HOLD})")
    if physics["shp"] > 0.6:
        reject_reasons.append(f"Bozuk sekil (SHP={physics['shp']:.2f} > 0.60)")
    if reject_reasons:
        return "REJECT", reject_reasons

    # HOLD: gercek sinyal ama insan/teleskop incelemesi gerek (anlik Telegram spami yok)
    hold_reasons = []
    if physics["n_transits"] < MIN_TRANSITS_READY:
        hold_reasons.append(f"Yalniz {physics['n_transits']} gecis (READY icin >= {MIN_TRANSITS_READY})")
    if physics["v_shape_ratio"] < V_SHAPE_WING_MIN:
        hold_reasons.append(f"V-sekilli / grazing (kanat/merkez={physics['v_shape_ratio']:.2f})")

    # Kayma sig gecislerde seyrelir; yalniz anlamlilik yuksekse elemek yerine insan incelemesi
    if csig is not None and csig > CENTROID_SIGMA_MAX:
        hold_reasons.append(f"Centroid kaymasi anlamli ({csig:.1f} sigma, {coff:.2f}\")")

    target = gaia.get("target") or {}
    ruwe = target.get("RUWE")
    if ruwe is not None and np.isfinite(ruwe) and ruwe >= gaia_neb.RUWE_HIGH:
        hold_reasons.append(f"Gaia RUWE={ruwe:.2f} >= {gaia_neb.RUWE_HIGH}")

    open_21 = [n for n in gaia.get("neighbors_21", []) if not str(n.get("sg1", "")).startswith("Cleared")]
    if open_21:
        hold_reasons.append(f"21\" icinde elenemeyen {len(open_21)} Gaia komsusu")
    open_42_bright = [
        n for n in gaia.get("neighbors_150", [])
        if 21.0 < n.get("sep_arcsec", 999) <= 42.0
        and not str(n.get("sg1", "")).startswith("Cleared")
        and n.get("delta_mag") is not None and n["delta_mag"] < 3.0
    ]
    if open_42_bright:
        hold_reasons.append(f"21\"-42\" icinde parlak {len(open_42_bright)} komsu (dm < 3)")
    # Kanat akisi uzaklikla duser: burada yalniz hedeften parlak yildiz gecisi taklit edebilir
    open_far_bright = [
        n for n in gaia.get("neighbors_150", [])
        if 42.0 < n.get("sep_arcsec", 999) <= FAR_NEIGHBOR_ARCSEC
        and not str(n.get("sg1", "")).startswith("Cleared")
        and n.get("delta_mag") is not None and n["delta_mag"] < 0.0
    ]
    if open_far_bright:
        hold_reasons.append(f"42\"-{FAR_NEIGHBOR_ARCSEC:.0f}\" icinde hedeften parlak {len(open_far_bright)} komsu")

    if catalog.get("prior_report"):
        hold_reasons.append(f"prior_report (bagimsiz kurtarma): {', '.join(catalog.get('prior_sources', []))}")

    warnings = [SIMBAD_WARNING] if catalog.get("simbad_unchecked") else []
    if hold_reasons:
        return "HOLD", hold_reasons + warnings

    return "READY", ["Katalog (NO_MATCH) ve tum fiziksel/Gaia kontrolleri temiz"] + warnings


# ------------------------------------------------------------------ Kompakt PNG grafigi
def save_candidate_plot(time, flux, period, t0, duration_d, record, out_path):
    """READY aday icin tek-aday faz-katlanmis transit + odd/even kucuk PNG grafigi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.asarray(time, dtype=np.float64)
    f = np.asarray(flux, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(f)
    t, f = t[valid], f[valid]

    dt_h = (((t - t0 + 0.5 * period) % period) - 0.5 * period) * 24.0
    dur_h = duration_d * 24.0
    win_h = max(3.5 * dur_h, 4.0)
    near = np.abs(dt_h) <= win_h

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=115, sharey=True)

    # Sol: Tum gecisler faz-katlanmis + kutulu
    ax1.scatter(dt_h[near], (f[near] - 1.0) * 1e6, s=5, alpha=0.25, color="#4a6fa5", edgecolors="none")
    if np.sum(near) >= 15:
        nb = min(41, max(11, int(np.sum(near) // 5)))
        b_y, b_e, _ = binned_statistic(dt_h[near], (f[near] - 1.0) * 1e6, statistic="median", bins=nb)
        b_x = 0.5 * (b_e[:-1] + b_e[1:])
        ax1.plot(b_x, b_y, "o-", ms=3.5, lw=1.3, color="#111827", label="Kutulu medyan")
    ax1.axvline(-0.5 * dur_h, ls="--", lw=0.8, color="#9ca3af")
    ax1.axvline(0.5 * dur_h, ls="--", lw=0.8, color="#9ca3af")
    ax1.axhline(0.0, ls=":", lw=0.8, color="#6b7280")
    ax1.set_title("Faz-Katlanmis Gecis", fontsize=10)
    ax1.set_xlabel("Gecis merkezinden saat")
    ax1.set_ylabel("Aki farki (ppm)")
    ax1.legend(fontsize=8, loc="lower right")

    # Sag: Odd vs Even karsilastirmasi
    tr_num = np.round((t - t0) / period).astype(np.int64)
    odd = near & (tr_num % 2 != 0)
    even = near & (tr_num % 2 == 0)
    for mask, color, lbl in ((odd, "#d97706", "Tek (Odd)"), (even, "#2563eb", "Cift (Even)")):
        if np.sum(mask) >= 10:
            nb = min(25, max(7, int(np.sum(mask) // 4)))
            by, be, _ = binned_statistic(dt_h[mask], (f[mask] - 1.0) * 1e6, statistic="median", bins=nb)
            bx = 0.5 * (be[:-1] + be[1:])
            ax2.plot(bx, by, "o-", ms=3.5, lw=1.2, color=color, label=lbl)
    ax2.axhline(0.0, ls=":", lw=0.8, color="#6b7280")
    ax2.set_title("Tek vs Cift (Odd / Even)", fontsize=10)
    ax2.set_xlabel("Gecis merkezinden saat")
    ax2.legend(fontsize=8, loc="lower right")

    oe_txt = f"{record['odd_even_sigma']:.1f}s" if record.get("odd_even_sigma") is not None else "n/a"
    fig.suptitle(
        f"TIC {record['tic_id']} | P={record['period']:.4f}d | {record['depth_ppm']:.0f} ppm | "
        f"Rp~{record['rp_rearth']:.1f} Re | SNR={record['snr']:.1f} | O/E={oe_txt} | Sec={record['secondary_sigma']:.1f}s",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=115)
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------ JSON / MD durum dosyalari
def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def save_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def default_queue_status():
    return {
        "bundle_target": DEFAULT_BUNDLE_TARGET,
        "annual_target": DEFAULT_ANNUAL_TARGET,
        "bundle_alerted": False,
        "counts": {"READY": 0, "HOLD": 0, "REJECT": 0, "EB_BYPRODUCT": 0},
        "notified_tics": [],
        "updated_utc": "",
    }


def update_state_files(records, status_path=QUEUE_STATUS_PATH, analysis_path=ANALYSIS_PATH, dossier_path=DOSSIER_PATH):
    """ANALYSIS.json, QUEUE_STATUS.json ve DOSSIER.md dosyalarini gunceller."""
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    analysis = load_json(analysis_path, {"candidates": {}, "updated_utc": ""})
    if not isinstance(analysis.get("candidates"), dict):
        analysis["candidates"] = {}

    failed = analysis.setdefault("failed_attempts", {})
    for rec in records:
        tic = str(rec["tic_id"])
        if rec.get("verdict") == "FAILED":
            # Gecici hata: MAX_VET_RETRIES kosuya kadar tekrar denenir, sonra HOLD olarak kilitlenir
            last_error = "; ".join(rec.get("reasons", [])) or "unknown"
            entry = failed.get(tic, {"count": 0})
            entry = {"count": int(entry.get("count", 0)) + 1, "last_error": last_error}
            if entry["count"] < MAX_VET_RETRIES:
                failed[tic] = entry
                continue
            failed.pop(tic, None)
            rec = {**rec, "verdict": "HOLD", "reasons": [f"auto_vet_failed_{MAX_VET_RETRIES}x: {last_error}"]}
        else:
            failed.pop(tic, None)
        analysis["candidates"][tic] = rec

    analysis["updated_utc"] = now_utc
    save_json(analysis_path, analysis)

    qs = load_json(status_path, default_queue_status())
    counts = {"READY": 0, "HOLD": 0, "REJECT": 0, "EB_BYPRODUCT": 0}
    for c in analysis["candidates"].values():
        v = c.get("verdict")
        if v in counts:
            counts[v] += 1
    qs["counts"] = counts
    qs["updated_utc"] = now_utc
    save_json(status_path, qs)

    write_dossier_md(analysis["candidates"], qs, dossier_path)
    return qs, analysis


def write_dossier_md(candidates, queue_status, path=DOSSIER_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    c = queue_status["counts"]
    lines = [
        "# TESS Planet Hunter — Auto-Vet Dossier",
        "",
        f"Son guncelleme: `{queue_status.get('updated_utc', '')}`  ",
        f"Paket: **{c['READY']} / {queue_status['bundle_target']} READY** | "
        f"Yillik Hedef: **{queue_status['annual_target']}** | "
        f"HOLD: {c['HOLD']} | EB_BYPRODUCT: {c['EB_BYPRODUCT']} | REJECT: {c['REJECT']}",
        "",
        "## READY Gezegen Adaylari",
        "",
        "| TIC | Sektor | P (g) | T0 (BTJD) | Derinlik (ppm) | Rp (Re / RJ) | SNR | O/E s | Sec s | ExoFOP |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    ready = sorted((x for x in candidates.values() if x.get("verdict") == "READY"), key=lambda x: -float(x.get("snr", 0)))
    for x in ready:
        oe = f"{x['odd_even_sigma']:.1f}" if x.get("odd_even_sigma") is not None else "-"
        lines.append(
            f"| {x['tic_id']} | {x.get('sector', '')} | {x['period']:.5f} | {x['t0']:.4f} | "
            f"{x['depth_ppm']:.0f} | {x['rp_rearth']:.2f} / {x['rp_rjup']:.2f} | "
            f"{x['snr']:.1f} | {oe} | {x['secondary_sigma']:.1f} | "
            f"[ExoFOP](https://exofop.ipac.caltech.edu/tess/target.php?id={x['tic_id']}) |"
        )
    if not ready:
        lines.append("| *(henuz READY aday yok)* | | | | | | | | | |")

    holds = sorted((x for x in candidates.values() if x.get("verdict") == "HOLD"), key=lambda x: -float(x.get("snr", 0)))
    lines += [
        "",
        "## HOLD Adaylari (Pazar Ozeti)",
        "",
        "| TIC | P (g) | Derinlik (ppm) | Rp (Re) | SNR | Gerekce |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for x in holds[:50]:
        lines.append(
            f"| {x['tic_id']} | {x['period']:.5f} | {x['depth_ppm']:.0f} | {x['rp_rearth']:.2f} | "
            f"{x['snr']:.1f} | {'; '.join(x.get('reasons', []))} |"
        )
    if not holds:
        lines.append("| *(HOLD aday yok)* | | | | | |")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ Canli kosu giris noktasi
def _simbad_locked(rec):
    """SIMBAD kesintisi yuzunden 3 denemede HOLD'a kilitlenmis eski kayit; yeniden vetlenir."""
    reason = "; ".join(rec.get("reasons", []))
    return reason.startswith("auto_vet_failed_") and "Katalog API hatasi" in reason and "simbad" in reason


def _load_unvetted_candidates(scan_log_path, analysis_path, max_candidates=20):
    if not os.path.exists(scan_log_path):
        return []
    analysis = load_json(analysis_path, {"candidates": {}})
    done = {tic for tic, rec in analysis.get("candidates", {}).items() if not _simbad_locked(rec)}
    df = pd.read_csv(scan_log_path, dtype={"tic_id": str})
    cand = df[df["status"] == "candidate"].drop_duplicates(subset=["tic_id"], keep="last")
    rows = [r for r in cand.to_dict("records") if str(r["tic_id"]) not in done]
    return rows[-max_candidates:] if max_candidates else rows


def centroid_at_times(lc, t):
    """Duzlestirmede kalan t noktalarina karsilik gelen MOM_CENTR1/2 (yoksa None, None)."""
    if "mom_centr1" not in lc.colnames or "mom_centr2" not in lc.colnames:
        return None, None
    _, idx, pos = np.intersect1d(np.asarray(lc.time.value, dtype=np.float64), t, return_indices=True)
    cx, cy = np.full(len(t), np.nan), np.full(len(t), np.nan)
    cx[pos] = np.asarray(lc["mom_centr1"].value, dtype=np.float64)[idx]
    cy[pos] = np.asarray(lc["mom_centr2"].value, dtype=np.float64)[idx]
    return cx, cy


def _sector_label(value):
    """CSV float okur (82.0); etiket tam sayi olur."""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError, OverflowError):
        return ""


def multisector_check(tic, period, t0, dur_d, sector, data_uri, loader=None):
    """Erisilebilen butun SPOC + TESS-SPOC sektorlerini birlestirir. Doner: n_sectors, combined_snr, z, loo_snr."""
    from vetting import multisector as ms
    loader = loader or ms.load_sectors
    include = [(int(sector), data_uri)] if sector and data_uri else None
    d = loader(tic, period, t0, dur_d, include=include, max_sectors=None)
    if d.get("missing_sectors"):
        raise RuntimeError(f"sektor indirilemedi: {d['missing_sectors']}")
    keys = ("time", "flux", "flux_err", "sector")
    t, f, e, s = (np.concatenate([d[k], d["extra"][k]]) if d.get("extra") else d[k] for k in keys)
    try:
        # Taramanin tek-sektor periyodu uzak sektorlerde faz kaydirir; derinlikler rafine efemerisle karsilastirilir
        best = ms.refine_bls(t, f, e, period, dur_d, aliases=(1.0,))[0]
        combined, period, t0, dur_d = float(best["snr"]), best["period"], best["t0"], best["duration"]
    except RuntimeError:
        combined = None  # taban cizgisi 2P'den kisa: tek-sektor fizik SNR'i gecerli kalir
    sc = ms.sector_consistency(t, f, e, s, period, t0, dur_d)
    return {
        "n_sectors": int(len(np.unique(s))),
        "sectors": sorted(int(x) for x in np.unique(s)),
        "combined_snr": None if combined is None else round(combined, 2),
        "z": None if sc.get("z") is None else round(float(sc["z"]), 2),
        "loo_snr": None if sc.get("snr_loo") is None else round(float(sc["snr_loo"]), 2),
    }


def multisector_verdict(ms_res):
    """Doner: (None | 'REJECT' | 'HOLD', gerekce)."""
    from vetting.multisector import consistency_level
    comb, z, loo, n = ms_res.get("combined_snr"), ms_res.get("z"), ms_res.get("loo_snr"), ms_res.get("n_sectors", 1)
    if comb is not None and comb < MS_MIN_COMBINED_SNR:
        return "REJECT", f"multisector_low_snr: birlesik SNR={comb:.1f} < {MS_MIN_COMBINED_SNR} ({n} sektor)"
    level, code = consistency_level(z, loo)
    if level is None:
        return None, ""
    loo_txt = "yok" if loo is None else f"{loo:.1f}"
    return "REJECT" if level == "REJECT" else "HOLD", f"{code}: z={z:.1f}, LOO SNR={loo_txt} ({n} sektor)"


def _num(value, default=0.0):
    try:
        v = float(value)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def failed_record(row, error):
    """Istisna alan satir icin FAILED kaydi (DOSSIER tablosunun ihtiyac duydugu alanlarla)."""
    return {
        "tic_id": str(row["tic_id"]),
        "sector": _sector_label(row.get("sector", "")),
        "period": _num(row.get("period")),
        "t0": _num(row.get("t0")),
        "duration_h": _num(row.get("duration_h")),
        "depth_ppm": _num(row.get("depth_ppm")),
        "rp_rearth": 0.0,
        "rp_rjup": 0.0,
        "snr": 0.0,
        "verdict": "FAILED",
        "reasons": [str(error)[:300]],
        "plot_path": "",
        "vetted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def vet_single_row(row, plots_dir=PLOTS_DIR):
    """scan_log satirini indirir, katalog+fizik+Gaia kontrolunden gecirir ve kayit dondurur."""
    from lightkurve.utils import TessQualityFlags
    from pipeline.preprocessing import read_lightcurve_from_uri, clean_lightcurve
    from pipeline.worker import _flatten, PASS1_WINDOW_DAYS, PASS2_WINDOW_FACTOR, TRANSIT_MASK_WIDTH

    tic = str(row["tic_id"])
    period = float(row["period"])
    t0 = float(row["t0"])
    dur_d = float(row["duration_h"]) / 24.0
    data_uri = str(row.get("data_uri", ""))
    sector = _sector_label(row.get("sector", ""))

    raw = read_lightcurve_from_uri(data_uri, timeout=30, quality_bitmask="none")
    q = np.asarray(raw.quality.value, dtype=int)
    lc = clean_lightcurve(raw[(q & TessQualityFlags.HARD_BITMASK) == 0]).remove_nans().normalize()
    meta = getattr(lc, "meta", {}) or {}
    ra = float(meta["RA_OBJ"]) if meta.get("RA_OBJ") is not None else np.nan
    dec = float(meta["DEC_OBJ"]) if meta.get("DEC_OBJ") is not None else np.nan
    r_star = float(meta["RADIUS"]) if meta.get("RADIUS") is not None and np.isfinite(meta["RADIUS"]) else 1.0
    tmag = float(meta["TESSMAG"]) if meta.get("TESSMAG") is not None else None

    tmask = lc.create_transit_mask(period=period, transit_time=t0, duration=TRANSIT_MASK_WIDTH * dur_d)
    t, f = _flatten(lc, max(PASS1_WINDOW_DAYS, PASS2_WINDOW_FACTOR * dur_d), mask=tmask)

    cx, cy = centroid_at_times(lc, t)

    physics = vet_lightcurve_physics(t, f, period, t0, dur_d, r_star, centroid_x=cx, centroid_y=cy)
    catalog = check_catalog_novelty(tic, ra, dec, period)
    depth_frac = max(physics.get("depth_ppm", 0.0) * 1e-6, 1e-5)
    gaia = gaia_neb.gaia_neb(ra, dec, depth_frac, tmag=tmag) if np.isfinite(ra) and np.isfinite(dec) else {"status": "QUERY_FAILED: missing_coords"}

    verdict, reasons = classify_candidate(catalog, physics, gaia)
    ms_res = None
    if verdict == "READY":
        try:
            ms_res = multisector_check(tic, period, t0, dur_d, sector, data_uri)
            ms_verdict, ms_reason = multisector_verdict(ms_res)
            if ms_verdict:
                verdict, reasons = ms_verdict, [ms_reason] + reasons[1:]
        except Exception as e:
            # Coklu-sektor dogrulamasi yapilamadan READY (Telegram alarmi) verilmez; kosu tekrar dener
            verdict, reasons = "FAILED", [f"multisector: {type(e).__name__}: {e}"]
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    record = {
        "tic_id": tic,
        "sector": sector,
        "period": round(period, 6),
        "period_err": physics.get("period_err", 0.0),
        "t0": round(t0, 5),
        "duration_h": round(dur_d * 24.0, 3),
        "depth_ppm": physics.get("depth_ppm", 0.0),
        "rp_rearth": physics.get("rp_rearth", 0.0),
        "rp_rjup": physics.get("rp_rjup", 0.0),
        "snr": physics.get("snr", 0.0),
        "n_transits": physics.get("n_transits", 0),
        "odd_even_sigma": physics.get("odd_even_sigma"),
        "secondary_sigma": physics.get("secondary_sigma", 0.0),
        "v_shape_ratio": physics.get("v_shape_ratio", 1.0),
        "centroid_offset_arcsec": physics.get("centroid_offset_arcsec"),
        "centroid_sigma": physics.get("centroid_sigma"),
        "catalog_state": catalog["state"],
        "prior_report": catalog.get("prior_report", False),
        "prior_sources": catalog.get("prior_sources", []),
        "simbad_unchecked": catalog["simbad_unchecked"],
        "multisector": ms_res,
        "verdict": verdict,
        "reasons": reasons,
        "plot_path": "",
        "vetted_utc": now_utc,
    }
    if verdict == "READY":
        plot_path = os.path.join(plots_dir, f"TIC_{tic}.png")
        save_candidate_plot(t, f, period, t0, dur_d, record, plot_path)
        record["plot_path"] = plot_path
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description="Otomatik TESS aday dogrulama (auto-vet)")
    ap.add_argument("--scan-log", default=os.path.join("data", "scan_log_v4.csv"))
    ap.add_argument("--max-candidates", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true", help="Durum dosyalarina yazmadan ve Telegram atmadan raporla")
    ap.add_argument("--notify", action="store_true", help="Yeni READY adaylar icin Telegram bildirimi gonder")
    ap.add_argument("--private-logs", action="store_true", help="Acik CI loglarinda READY/HOLD TIC kimliklerini gizle")
    args = ap.parse_args(argv)

    rows = _load_unvetted_candidates(args.scan_log, ANALYSIS_PATH, args.max_candidates)
    print(f"[auto-vet] Elenmemis aday sayisi: {len(rows)} (dry_run={args.dry_run})")
    if args.dry_run:
        for r in rows:
            print(f"  [dry-run] TIC {r['tic_id']} | P={r.get('period')}g | SDE={r.get('sde')} | S{r.get('sector')}")
        return 0

    if not rows:
        print("[auto-vet] Kuyruk bos; durum dosyalari degismedi.")
        if args.notify:
            from pipeline.telegram_notify import notify_new_ready
            notify_new_ready()  # onceki kosuda gonderilemeyen bildirimler icin
        return 0

    records = []
    for r in rows:
        try:
            rec = vet_single_row(r)
        except Exception as e:
            rec = failed_record(r, f"{type(e).__name__}: {e}")
        records.append(rec)
        if args.private_logs and rec["verdict"] in ("READY", "HOLD", "FAILED"):
            print(f"  [{rec['verdict']}] 1 aday siniflandirildi (detaylar yalnizca ozel Telegram / gizli cache icinde)")
        else:
            print(f"  [{rec['verdict']}] TIC {rec['tic_id']} | P={rec['period']:.4f}g | SNR={rec['snr']} | {'; '.join(rec['reasons'])}")

    qs, analysis = update_state_files(records)
    if args.notify:
        from pipeline.telegram_notify import notify_new_ready
        notify_new_ready(qs, analysis, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
