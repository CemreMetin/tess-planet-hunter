"""CTOI dossier giris noktasi.

python -m vetting.run_dossier 150101472 [--period P --t0 T0_BTJD --duration_h D]
python -m vetting.run_dossier pending_candidates/scored_XXXX.npz [--top 5]
Cikti: docs/dossiers/TIC_<id>/ (vetting.json, dossier.md, diagnostic_sheet.png)
"""
import argparse
import datetime
import glob
import json
import os
import numpy as np
import pandas as pd

from vetting import catalogs, multisector, flux_suite, gaia_neb, pixel_centroid

VETTER_VERSION = "v4-vetter-B2"
DOSSIER_DIR = os.path.join("docs", "dossiers")
BTJD_OFFSET = 2457000.0
RUWE_REJECT = 1.4


# ---------------------------------------------------------------- parametre cozumu
def params_from_logs(tic):
    """scan_log_v4 -> scan_log (son aday satiri, yoksa son sonlu periyotlu satir) -> pending batch npz.

    Doner: (P, T0, dur_h, kaynak, kesif sektoru [(sektor, data_uri)] | None) | None.
    """
    for name in ("scan_log_v4", "scan_log"):
        path = os.path.join("data", f"{name}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, dtype={"tic_id": str})
        df = df[(df["tic_id"] == str(tic)) & np.isfinite(pd.to_numeric(df["period"], errors="coerce"))]
        if len(df):
            cand = df[df["status"] == "candidate"]
            r = (cand if len(cand) else df).iloc[-1]
            found_in = [(int(r["sector"]), r["data_uri"])] if pd.notna(r["sector"]) and pd.notna(r["data_uri"]) else None
            return float(r["period"]), float(r["t0"]), float(r["duration_h"]), name, found_in
    for path in sorted(glob.glob(os.path.join("pending_candidates", "*.npz")), reverse=True):
        with np.load(path, allow_pickle=True) as d:
            tics = d["tic_ids"].astype(str)
            if str(tic) in tics and "t0" in d:
                i = int(np.where(tics == str(tic))[0][0])
                s = d["scalars"][i]
                return float(s[0]), float(d["t0"][i]), float(s[5]), os.path.basename(path), None
    return None


def targets_from_npz(path, top):
    with np.load(path, allow_pickle=True) as d:
        tics = d["tic_ids"].astype(str)[:top]
        s = d["scalars"][:top]
        t0 = d["t0"][:top] if "t0" in d else np.full(len(tics), np.nan)
    return [(tic, float(s[i, 0]), float(t0[i]), float(s[i, 5])) for i, tic in enumerate(tics)]


# ---------------------------------------------------------------- karar
def decide(r):
    """PASS / REVIEW / REJECT ve gerekceler. REJECT: astrofiziksel yanlis pozitif kaniti; REVIEW: eksik / supheli."""
    reject, review = [], []
    cat = r["catalog_summary"]
    if cat["eb_match"]:
        reject.append(f"Ayni / harmonik periyotlu EB kaydi: {', '.join(cat['eb_match'])}")
    if cat["variable_match"]:
        review.append(f"VSX degisken yildiz harmonik eslesmesi: {', '.join(cat['variable_match'])}")
    if cat["nearby_toi_harmonic"]:
        review.append(f"150\" icinde ayni periyotlu TOI/CTOI (kaynak komsu olabilir): {', '.join(cat['nearby_toi_harmonic'])}")
    for src in cat["query_failed"]:
        review.append(f"Katalog sorgusu basarisiz: {src}")

    fs = r["flux"]
    if not str(fs["leo_status"]).startswith("OK"):
        review.append(f"LEO-Vetter calismadi: {fs['leo_status']}")
    if fs["leo"]["FP"]:
        reject.append("LEO FP: " + "; ".join(fs["leo"]["FP"]))
    if fs["leo"]["FA"]:
        review.append("LEO FA: " + "; ".join(fs["leo"]["FA"]))
    if fs["lpp"]["pass"] is False:
        review.append(f"LPP={fs['lpp']['norm_lpp']:.2f} > {flux_suite.LPP_MAX}")
    elif fs["lpp"]["pass"] is None:
        review.append(f"LPP calismadi: {fs['lpp']['status']}")

    level, msg = multisector.consistency_flag(r.get("sector_consistency") or {})
    if level:
        (reject if level == "REJECT" else review).append(msg)

    if r["multisector"]["crowdsap_audit"]["warning"]:
        review.append("CROWDSAP: " + r["multisector"]["crowdsap_audit"]["warning"])

    g = r["gaia"]
    if not str(g["status"]).startswith("OK"):
        review.append(f"Gaia sorgusu: {g['status']}")
    if g["target"] and g["target"].get("RUWE") is not None and np.isfinite(g["target"]["RUWE"]) and g["target"]["RUWE"] >= RUWE_REJECT:
        review.append(f"RUWE={g['target']['RUWE']:.2f}")
    open_nb = [n for n in g["neighbors_150"] if not n["sg1"].startswith("Cleared")]
    if any(n["sep_arcsec"] <= catalogs.CONE_NEAR_ARCSEC for n in open_nb):
        review.append(f"21\" icinde SG1 ile elenemeyen {sum(n['sep_arcsec'] <= 21 for n in open_nb)} komsu")

    c = r["centroid"]
    if c.get("status") != "OK":
        review.append(f"Centroid: {c.get('status')}")
    elif c["offset_flag"]:
        reject.append(f"Fark goruntusu merkezi hedeften {c['offset_arcsec']}\" ({c['significance']} sigma) kayik")

    known = cat["known_toi"]
    decision = "REJECT" if reject else ("REVIEW" if review else "PASS")
    return {"decision": decision, "reject": reject, "review": review, "known_object": known}


# ---------------------------------------------------------------- calistirma
def run_one(tic, period=None, t0=None, dur_h=None, outdir=DOSSIER_DIR):
    tic = str(tic)
    src = "cli"
    found = params_from_logs(tic)
    include = found[4] if found else None  # periyot disaridan gelse de sinyalin bulundugu sektor fite girer
    if period is None and found:
        period, t0, dur_h, src = found[:4]
    print(f"TIC {tic}: sektorler indiriliyor...")
    if period is None or t0 is None or not np.isfinite(t0):
        ms = multisector.load_sectors(tic, include=include)
        first = ms["sector"] == ms["sectors"][0]
        period, t0, dur = multisector.blind_bls(ms["time"][first], ms["flux"][first], ms["flux_err"][first])
        dur_h, src = dur * 24, f"blind_bls_S{ms['sectors'][0]}"
    else:
        ms = multisector.load_sectors(tic, period, t0, dur_h / 24, include=include)
    print(f"  baslangic efemerisi ({src}): P={period:.5f} T0={t0:.4f} dur={dur_h:.2f}h | sektorler {ms['sectors']}")

    best, aliases = multisector.refine_bls(ms["time"], ms["flux"], ms["flux_err"], period, dur_h / 24)
    P, T0, dur = best["period"], best["t0"], best["duration"]
    # Rafine efemerisle maskeyi yeniden kur (alias secildiyse eski maske gecislerin yarisini kacirir)
    flat = multisector.flatten_sector(ms["time"], ms["raw"], P, T0, dur)
    ok = np.isfinite(flat)
    for k in ("time", "raw", "flux_err", "sector"):
        ms[k] = ms[k][ok]
    ms["flux"] = flat[ok]
    meta = ms["meta"] or {}
    sc_t, sc_f, sc_e, sc_s = ms["time"], ms["flux"], ms["flux_err"], ms["sector"]
    if ms["extra"]:  # TESS-SPOC dolgu sektorleri: yalnizca tutarlilik tablosu
        x = ms["extra"]
        xflat = multisector.flatten_sector(x["time"], x["raw"], P, T0, dur)
        ok = np.isfinite(xflat)
        sc_t, sc_f = np.concatenate([sc_t, x["time"][ok]]), np.concatenate([sc_f, xflat[ok]])
        sc_e, sc_s = np.concatenate([sc_e, x["flux_err"][ok]]), np.concatenate([sc_s, x["sector"][ok]])
    sc = multisector.sector_consistency(sc_t, sc_f, sc_e, sc_s, P, T0, dur)
    ra, dec, tmag = float(meta.get("RA_OBJ")), float(meta.get("DEC_OBJ")), meta.get("TESSMAG")
    print(f"  rafine: P={P:.6f} T0={T0:.5f} dur={dur * 24:.2f}h depth={best['depth'] * 1e6:.0f}ppm alias=x{best['alias']}")

    print("  katalog capraz eslestirme...")
    cm = catalogs.cross_match(tic, ra, dec, P, has_spoc_dv=ms["has_spoc_dv"])
    print("  LEO-Vetter + LPP...")
    fs = flux_suite.flux_suite(tic, ms, P, T0, dur, meta)
    depth = fs["params"]["depth_ppm"]["value"] / 1e6
    if not np.isfinite(depth) or depth <= 0:
        depth = best["depth"]
    print("  Gaia DR3 + NEB...")
    g = gaia_neb.gaia_neb(ra, dec, depth, float(tmag) if tmag is not None else None)
    in_per_sector = {s: int(np.sum((ms["sector"] == s) & multisector.transit_mask(ms["time"], P, T0, dur, width=0.8))) for s in ms["sectors"]}
    # FFI kesif sektorunun TPF'i yok: centroid icin 2 dk SPOC sektorleri oncelikli
    primary = max([s for s in ms["sectors"] if s in ms["all_sectors"]] or ms["sectors"], key=in_per_sector.get)
    print(f"  TPF centroid (S{primary})...")
    cen = pixel_centroid.pixel_centroid(tic, primary, ra, dec, P, T0, dur)
    gaia_neb.apply_centroid_clearance(g, cen)

    result = {
        "tic": tic, "ra": ra, "dec": dec, "tmag": float(tmag) if tmag is not None else None,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "vetter_version": VETTER_VERSION,
        "initial_ephemeris": {"period": period, "t0": t0, "dur_h": dur_h, "source": src},
        "refined": best, "aliases": aliases,
        "multisector": {k: ms[k] for k in ("sectors", "all_sectors", "n_available", "crowdsap", "crowdsap_audit", "has_spoc_dv",
                                           "provenance", "extra_sectors")},
        "sector_consistency": sc, "catalog": cm, "catalog_summary": catalogs.summarize(cm), "flux": fs, "gaia": g, "centroid": cen,
    }
    result["verdict"] = decide(result)
    folder = write_outputs(result, ms, outdir)
    print(f"  karar: {result['verdict']['decision']} -> {folder}")
    return result, folder


# ---------------------------------------------------------------- cikti
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not isinstance(v, np.ndarray) and k != "tlc"}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if x is None or isinstance(x, (str, int, bool)):
        return x
    return str(x)


def _pm(p, fmt):
    v, s = p["value"], p["sigma"]
    if not (np.isfinite(v) and np.isfinite(s)):
        return f"{v:{fmt}} ± ?"
    return f"{v:{fmt}} ± {s:{fmt}}" if float(f"{s:{fmt}}") > 0 else f"{v:{fmt}} ± {s:.2g}"


def exofop_note(r):
    p, v, c, fs = r["flux"]["params"], r["verdict"], r["centroid"], r["flux"]
    cen = (f"TPF diff-image centroid offset {c['offset_arcsec']}\" ({c['significance']} sigma, S{c['sector']})"
           if c.get("status") == "OK" else "centroid not available")
    lpp = f"LPP={fs['lpp']['norm_lpp']:.2f}" if fs["lpp"]["norm_lpp"] is not None else "LPP n/a"
    leo = "LEO-Vetter FA/FP passed" if not (fs["leo"]["FA"] or fs["leo"]["FP"]) else \
        f"LEO-Vetter flags: {len(fs['leo']['FA'])} FA, {len(fs['leo']['FP'])} FP"
    product = "TESS SPOC 2-min" if r["multisector"].get("provenance", "SPOC") == "SPOC" else "TESS-SPOC FFI"
    ffi = [f"S{s}" for s in r["multisector"]["sectors"] if s not in r["multisector"]["all_sectors"]]
    if ffi:
        product += f" + TESS-SPOC FFI ({','.join(ffi)})"
    return (f"Transit-like signal in {product} PDCSAP, sectors {','.join(map(str, r['multisector']['sectors']))}. "
            f"P={_pm(p['period'], '.6f')} d, Epoch={p['t0']['value'] + BTJD_OFFSET:.5f} ± {p['t0']['sigma']:.5f} BJD_TDB, "
            f"depth={_pm(p['depth_ppm'], '.0f')} ppm, duration={_pm(p['dur_h'], '.3f')} h. "
            f"{leo}; {lpp}; {cen}; SG1 dm_max={r['gaia']['dm_sg1']:.2f} mag; "
            f"{sum(not n['sg1'].startswith('Cleared') for n in r['gaia']['neighbors_150'])} Gaia neighbors within 150\" not cleared. "
            f"Independent vetting: GezegenAvcisi {VETTER_VERSION}.")


def write_markdown(r, path):
    v, p, fs, g, c, ms = r["verdict"], r["flux"]["params"], r["flux"], r["gaia"], r["centroid"], r["multisector"]
    L = [f"# TIC {r['tic']} — CTOI Dossier", "",
         f"**Karar: {v['decision']}**  ·  {r['generated_utc']}  ·  {r['vetter_version']}", ""]
    if v["known_object"]:
        L += [f"> **Bilinen nesne:** {', '.join(v['known_object'])} — ExoFOP'ta zaten kayitli; yeni CTOI olarak gonderme, gerekirse mevcut kayda yorum ekle.", ""]
    L += ["## Gerekceler", ""] + [f"- REJECT: {x}" for x in v["reject"]] + [f"- REVIEW: {x}" for x in v["review"]]
    if not (v["reject"] or v["review"]):
        L.append("- Tum kontroller temiz.")
    L += ["", "## 4 parametre", "", "| Parametre | Deger | Kaynak |", "|---|---|---|",
          f"| Periyot (g) | {_pm(p['period'], '.7f')} | {p['period']['source']} |",
          f"| T0 (BTJD) | {_pm(p['t0'], '.5f')} | {p['t0']['source']} |",
          f"| T0 (BJD_TDB) | {p['t0']['value'] + BTJD_OFFSET:.5f} | |",
          f"| Derinlik (ppm) | {_pm(p['depth_ppm'], '.0f')} | {p['depth_ppm']['source']} |",
          f"| Sure (s) | {_pm(p['dur_h'], '.3f')} | {p['dur_h']['source']} |", "",
          f"Baslangic efemerisi: P={r['initial_ephemeris']['period']:.5f} ({r['initial_ephemeris']['source']}); "
          f"dar BLS alias secimi: x{r['refined']['alias']} (SNR {r['refined']['snr']:.1f}).", "",
          "## Katalog eslesmeleri", "", "| Kaynak | ID | Ayrim (\") | P_kat (g) | Harmonik | Not |", "|---|---|---|---|---|---|"]
    for m in r["catalog"]["matches"]:
        note = m.get("TFOPWG Disposition") or m.get("User Disposition") or m.get("Type") or m.get("Morph") or ""
        L.append(f"| {m['source']} | {m['id']} | {m['sep_arcsec']} | {m['period']} | {m['harmonic']} | {note} |")
    L += ["", "Sorgu durumu: " + ", ".join(f"{k}={s}" for k, s in r["catalog"]["status"].items()),
          f"SPOC DV (TCE) urunu: {ms['has_spoc_dv']}", "",
          "## Coklu sektor & CROWDSAP", "",
          f"Kullanilan sektorler ({ms.get('provenance', 'SPOC')}): {ms['sectors']} (mevcut {ms['n_available']}: {ms['all_sectors']})"
          + (f"; yalnizca tutarlilik tablosu icin TESS-SPOC FFI: {ms['extra_sectors']}" if ms.get("extra_sectors") else ""), "",
          "CROWDSAP: " + ", ".join(f"S{k}={v:.3f}" if v is not None else f"S{k}=?" for k, v in ms["crowdsap"].items())
          + f" — {ms['crowdsap_audit']['warning'] or 'tutarli'}", "",
          "## Sektor tutarliligi", "", "| Sektor | Gecis | Nokta | Derinlik (ppm) | Hata (ppm) | SNR | Hata yontemi |", "|---|---|---|---|---|---|---|"]
    sc = r.get("sector_consistency") or {"table": [], "status": "yok"}
    for row in sc["table"]:
        L.append(f"| {row['sector']} | {row['n_transits']} | {row['n_in']} | {row['depth_ppm']:.0f} | {row['err_ppm']:.0f} | {row['snr']:.1f} | {row['err_method']} |")
    L += ["", (f"S{sc['s_max']} vs digerleri: z = {sc['z']:.2f} (esik {multisector.SECTOR_Z_FLAG}), "
               f"LOO SNR = {'yok' if sc['snr_loo'] is None else format(sc['snr_loo'], '.2f')} (REJECT < {multisector.LOO_SNR_REJECT} z ile, REVIEW < {multisector.LOO_SNR_REVIEW}); durum {sc['status']}")
          if sc.get("z") is not None else f"Tutarlilik testi yok: {sc['status']}", "",
          "## LEO-Vetter & LPP", "", f"LEO durumu: {fs['leo_status']}", ""]
    lm = fs["leo_metrics"]
    for k in ("MES", "N_transit", "SHP", "DMM", "mean_chases", "max_SES", "sine_sig", "sig_dep", "transit_sig_dep",
              "transit_sig_epo", "transit_b", "transit_RpRs", "Rp", "sig_pri", "sig_sec", "Fred", "FA1", "FA2"):
        if k in lm:
            val = lm[k]
            L.append(f"- {k} = {val:.4g}" if isinstance(val, float) and np.isfinite(val) else f"- {k} = {val}")
    L += [f"- FA bayraklari: {fs['leo']['FA'] or 'yok'}", f"- FP bayraklari: {fs['leo']['FP'] or 'yok'}",
          f"- LPP: {fs['lpp']['norm_lpp']} (esik <= {flux_suite.LPP_MAX}, durum {fs['lpp']['status']})", "",
          "## Gaia DR3 & NEB", "", f"Durum: {g['status']}"]
    if g["target"]:
        t = g["target"]
        cen_excl = f"{g['centroid_exclusion_arcsec']}\"" if g.get("centroid_exclusion_arcsec") else "yok (centroid kayik ya da yok)"
        L += [f"Hedef: Gaia DR3 {t['source_id']} (G={t['Gmag']:.3f}, RUWE={t['RUWE']}, ipd_frac_multi_peak={t['IPDfmp']}, NSS={t['NSS']})",
              f"Bayraklar: {g['flags'] or 'yok'}", f"SG1 esigi: dm_max = {g['dm_sg1']:.2f} mag; centroid dislama yaricapi: {cen_excl}", "",
              "| Gaia DR3 | Ayrim (\") | G | dm | SG1 |", "|---|---|---|---|---|"]
        for n in g["neighbors_150"][:25]:
            L.append(f"| {n['source_id']} | {n['sep_arcsec']} | {n['Gmag']:.2f} | {n['delta_mag']} | {n['sg1']} |")
        if len(g["neighbors_150"]) > 25:
            L.append(f"| ... {len(g['neighbors_150']) - 25} komsu daha (vetting.json) | | | | |")
    L += ["", "## Piksel merkezi", ""]
    if c.get("status") == "OK":
        L += [f"Yontem: {c['centroid_method']} (S{c['sector']}, {c['n_transits']} gecis, {c['n_boot']} bootstrap, hedef konumu: {c['target_from']})",
              f"Kayma: {c['offset_arcsec']}\" ± {c['sigma_arcsec']}\" ({c['significance']} sigma) — {'KAYIK' if c['offset_flag'] else 'hedefle uyumlu'}",
              f"exovetter Centroid: {c['exovetter_centroid'].get('status')}"]
    else:
        L.append(f"Durum: {c.get('status')}")
    L += ["", "## ExoFOP notu (kopyala-yapistir)", "", "```", exofop_note(r), "```", "",
          "![diagnostic](diagnostic_sheet.png)", ""]
    open(path, "w", encoding="utf-8").write("\n".join(L))


def _binned(x, y, nbins, rng):
    edges = np.linspace(rng[0], rng[1], nbins + 1)
    idx = np.digitize(x, edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    med = np.array([np.nanmedian(y[ok][idx[ok] == i]) if np.any(idx[ok] == i) else np.nan for i in range(nbins)])
    return 0.5 * (edges[1:] + edges[:-1]), med


def write_sheet(r, ms, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, f = ms["time"], ms["flux"]
    P, T0, dur = r["refined"]["period"], r["refined"]["t0"], r["refined"]["duration"]
    fp = r["flux"]["params"]
    if np.isfinite(fp["period"]["value"]):
        P, T0 = fp["period"]["value"], fp["t0"]["value"]
    ph = ((t - T0 + 0.5 * P) % P) / P - 0.5
    dh = ph * P * 24
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    fig.suptitle(f"TIC {r['tic']} — {r['verdict']['decision']} — P={P:.5f} d, depth={fp['depth_ppm']['value']:.0f} ppm", fontsize=13)

    a = ax[0, 0]
    a.plot(t, f, ",", color="0.6")
    a.set(title=f"Birlesik egri (sektorler {r['multisector']['sectors']})", xlabel="BTJD", ylabel="Normalize aki")
    tr = T0 + P * np.unique(np.round((t[np.abs(dh) < 0.5 * dur * 24] - T0) / P))  # yalnizca verisi olan gecisler
    a.plot(tr, np.full(len(tr), np.nanpercentile(f, 0.5)), "|", color="C3", ms=6)

    a = ax[0, 1]
    win = np.abs(dh) < 3 * dur * 24
    a.plot(dh[win], f[win], ".", color="0.75", ms=1)
    x, y = _binned(dh[win], f[win], 60, (-3 * dur * 24, 3 * dur * 24))
    a.plot(x, y, "o", color="k", ms=3)
    tlc = r["flux"].get("tlc")
    lm = r["flux"]["leo_metrics"]
    if tlc is not None and np.isfinite(lm.get("transit_aRs", np.nan)):
        from leo_vetter.models import TransitModel
        tm = TransitModel(P, T0, lm["transit_RpRs"], lm["transit_aRs"], lm["transit_b"],
                          r["flux"]["star"]["u1"], r["flux"]["star"]["u2"], lm["transit_zpt"])
        tt = T0 + np.linspace(-3 * dur, 3 * dur, 600)
        a.plot((tt - T0) * 24, tm.model(tm.params, tt), color="C3", lw=1.5, label="LEO batman fit")
        a.legend(loc="lower right", fontsize=8)
    a.set(title="Faz katli gecis + model", xlabel="Gecis ortasindan saat", ylabel="Aki")

    a = ax[0, 2]
    ep = np.round((t - T0) / P)
    for parity, col, lab in ((0, "C0", "cift"), (1, "C1", "tek")):
        sel = win & (ep % 2 == parity)
        if sel.any():
            x, y = _binned(dh[sel], f[sel], 40, (-2 * dur * 24, 2 * dur * 24))
            a.plot(x, y, "o-", color=col, ms=3, lw=1, label=f"{lab} ({len(np.unique(ep[sel]))})")
    a.legend(fontsize=8)
    a.set(title=f"Tek / cift gecis (LEO sig_dep={lm.get('sig_dep', float('nan')):.2f})", xlabel="Saat", ylabel="Aki")

    a = ax[1, 0]
    ph2 = np.where(ph < 0, ph + 1, ph)
    sec = np.abs(ph2 - 0.5) < 3 * dur / P
    a.plot((ph2[sec] - 0.5) * P * 24, f[sec], ".", color="0.75", ms=1)
    if sec.any():
        x, y = _binned((ph2[sec] - 0.5) * P * 24, f[sec], 50, (-3 * dur * 24, 3 * dur * 24))
        a.plot(x, y, "o", color="k", ms=3)
    a.axhline(np.nanmedian(f), color="C2", lw=0.8)
    a.set(title=f"Faz 0.5 ikincil (LEO sig_sec={lm.get('sig_sec', float('nan')):.2f})", xlabel="Faz 0.5'ten saat", ylabel="Aki")

    a = ax[1, 1]
    c = r["centroid"]
    if c.get("status") == "OK":
        im = a.imshow(c["diff_image"], origin="lower", cmap="viridis")
        a.contour(c["mean_image"], levels=5, colors="w", linewidths=0.5)
        a.plot(c["target_col"], c["target_row"], "r*", ms=14, label="hedef (WCS)")
        a.plot(c["diff_col"], c["diff_row"], "wx", ms=10, mew=2, label="fark merkezi")
        a.plot(c["oot_col"], c["oot_row"], "c+", ms=10, mew=2, label="gecis disi merkez")
        fig.colorbar(im, ax=a, fraction=0.046)
        a.legend(fontsize=7, loc="upper right")
        a.set(title=f"TPF S{c['sector']} fark goruntusu: {c['offset_arcsec']}\" ({c['significance']} sigma)")
    else:
        a.text(0.5, 0.5, str(c.get("status"))[:80], ha="center", wrap=True)
        a.set(title="TPF centroid")

    a = ax[1, 2]
    g = r["gaia"]
    if g["target"]:
        t0g = g["target"]
        cosd = np.cos(np.radians(t0g["dec"]))
        a.plot(0, 0, "r*", ms=16)
        for n in g["neighbors_150"]:
            dx, dy = (n["ra"] - t0g["ra"]) * cosd * 3600, (n["dec"] - t0g["dec"]) * 3600
            if abs(dx) > 60 or abs(dy) > 60:
                continue
            col = "C2" if n["sg1"].startswith("Cleared") else "C3"
            a.scatter(dx, dy, s=max(4, 120 - 8 * (n["Gmag"] - t0g["Gmag"])) if np.isfinite(n["Gmag"]) else 4, color=col, alpha=0.7)
            if np.isfinite(n["Gmag"]) and n["Gmag"] - t0g["Gmag"] < g["dm_sg1"]:
                a.annotate(f"{n['Gmag']:.1f}", (dx, dy), fontsize=7)
        a.add_patch(plt.Circle((0, 0), 21, fill=False, ls="--", color="k"))
        a.set(xlim=(60, -60), ylim=(-60, 60), aspect="equal", xlabel="dRA (\")", ylabel="dDec (\")",
              title=f"Gaia DR3 60\" (kirmizi: SG1 elenemez, dm<{g['dm_sg1']:.1f})")
    else:
        a.text(0.5, 0.5, str(g["status"]), ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_outputs(result, ms, outdir=DOSSIER_DIR):
    folder = os.path.join(outdir, f"TIC_{result['tic']}")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "vetting.json"), "w", encoding="utf-8") as fh:
        json.dump(_jsonable(result), fh, indent=2, ensure_ascii=False)
    write_markdown(result, os.path.join(folder, "dossier.md"))
    write_sheet(result, ms, os.path.join(folder, "diagnostic_sheet.png"))
    return folder


def main():
    ap = argparse.ArgumentParser(description="CTOI dossier uretir")
    ap.add_argument("target", help="TIC ID veya scored_*.npz / batch_*.npz")
    ap.add_argument("--period", type=float)
    ap.add_argument("--t0", type=float, help="BTJD")
    ap.add_argument("--duration_h", type=float)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    if a.target.endswith(".npz"):
        for tic, p, t0, d in targets_from_npz(a.target, a.top):
            try:
                run_one(tic, p, t0 if np.isfinite(t0) else None, d)
            except Exception as e:
                print(f"TIC {tic}: HATA {type(e).__name__}: {e}")
    else:
        run_one(a.target, a.period, a.t0, a.duration_h)


if __name__ == "__main__":
    main()
