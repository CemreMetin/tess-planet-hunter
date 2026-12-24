"""B2 — Coklu sektor birlestirme ve dar dogrusal izgarali BLS rafinasyonu."""
import time
import numpy as np
from astropy.timeseries import BoxLeastSquares
from astroquery.mast import Observations
from wotan import flatten as wotan_flatten
from pipeline.preprocessing import download_lightcurve_from_uri, query_lc_products

MAX_SECTORS = 8
CROWDSAP_MIN = 0.80
CROWDSAP_SPREAD = 0.05
MASK_WIDTH = 3.0  # +-1.5 x sure
WINDOW_FACTOR = 6.0
MIN_WINDOW_DAYS = 0.75
REFINE_FRAC = 0.02  # P0 etrafinda +-%2
ALIASES = (1.0, 2.0, 0.5)
DEPTH_SYS_FRAC = 0.10  # sektorler arasi seyreltme / PDC sistematigi: derin gercek gezegen z'ye takilmasin
SECTOR_Z_FLAG = 3.0
LOO_SNR_REJECT = 4.5  # z >= 3 ile birlikte
LOO_SNR_REVIEW = 5.0  # beyaz gurultu tavani ~4.3 + kirmizi gurultu payi
N_FAKE_EPOCHS = 100
FFI_FILL_BELOW = 3  # SPOC sektor sayisi bunun altindaysa tutarlilik tablosu TESS-SPOC ile doldurulur


def list_spoc_sectors(tic, max_retries=3, provenance="SPOC"):
    """MAST'taki tum *_lc.fits urunleri (sektor basina ilk). Doner: ([(sektor, data_uri)], has_spoc_dv)."""
    rows, dv = query_lc_products(provenance, max_retries, target_name=str(tic))
    sectors = {}
    for _, seq, url, _ in rows:
        sectors.setdefault(seq, url)
    return sorted(sectors.items()), bool(dv)


def pick_sectors(sectors, max_n=MAX_SECTORS):
    """Gozlem tarihine (sektor numarasi) esit aralikla yayilmis en fazla max_n sektor (None: hepsi); ilk ve son her zaman icinde."""
    if max_n is None or len(sectors) <= max_n:
        return list(sectors)
    idx = np.unique(np.round(np.linspace(0, len(sectors) - 1, max_n)).astype(int))
    return [sectors[i] for i in idx]


def crowdsap_audit(values):
    """CROWDSAP (aperture'daki hedef akisi orani). PDCSAP zaten duzeltilmis: sadece uyari, ikinci duzeltme yok."""
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"min": None, "max": None, "spread": None, "warning": "CROWDSAP yok"}
    warn = []
    if v.min() < CROWDSAP_MIN:
        warn.append(f"min CROWDSAP={v.min():.3f} < {CROWDSAP_MIN}")
    if v.max() - v.min() > CROWDSAP_SPREAD:
        warn.append(f"CROWDSAP sektorler arasi fark={v.max() - v.min():.3f} > {CROWDSAP_SPREAD}")
    return {"min": float(v.min()), "max": float(v.max()), "spread": float(v.max() - v.min()), "warning": "; ".join(warn) or None}


def transit_mask(t, period, t0, dur, width=MASK_WIDTH):
    return np.abs(((t - t0 + 0.5 * period) % period) - 0.5 * period) < 0.5 * width * dur


def flatten_sector(t, f, period, t0, dur):
    mask = transit_mask(t, period, t0, dur) if period else None
    window = max(MIN_WINDOW_DAYS, WINDOW_FACTOR * dur) if period else MIN_WINDOW_DAYS
    return wotan_flatten(t, f, method="biweight", window_length=window, break_tolerance=0.5, edge_cutoff=0.25, cval=5.0, mask=mask)


def _load_parts(sector_uris, period, t0, dur):
    """Sektorleri indirir, medyanla normalize eder ve duzlestirir. Doner: (parts, crowd, lcs, meta)."""
    parts, crowd, lcs, meta = [], {}, {}, None
    for sec, uri in sector_uris:
        for attempt in (1, 2):
            try:
                lc = download_lightcurve_from_uri(uri, timeout=90)
                break
            except Exception as e:
                lc = None
                print(f"  sektor {sec} indirilemedi (deneme {attempt}/2): {type(e).__name__}")
        if lc is None:
            continue
        t = np.asarray(lc.time.value, dtype=np.float64)
        med = float(np.nanmedian(lc.flux.value))
        f = np.asarray(lc.flux.value, dtype=np.float64) / med
        e = np.asarray(lc.flux_err.value, dtype=np.float64) / med
        flat = flatten_sector(t, f, period, t0, dur)
        ok = np.isfinite(flat)
        parts.append((t[ok], f[ok], flat[ok], e[ok], np.full(ok.sum(), sec)))
        crowd[sec] = lc.meta.get("CROWDSAP")
        lcs[sec] = lc
        meta = meta or dict(lc.meta)
    return parts, crowd, lcs, meta


def load_sectors(tic, period=None, t0=None, dur=None, max_sectors=MAX_SECTORS, include=None):
    """Doner: dict(time, raw, flux, flux_err, sector, sectors, crowdsap, meta, has_spoc_dv, provenance, extra, ...).

    SPOC 120 s yoksa TESS-SPOC FFI ana veri olur (v4 kuyrugu). SPOC < FFI_FILL_BELOW sektorse eksik sektorler
    TESS-SPOC ile "extra" olarak yuklenir: yalnizca sektor tutarlilik tablosuna girer (LEO/LPP karisik kadans gormez).
    period None ise kor (maskesiz) duzlestirme yapilir.
    include=[(sektor, data_uri)]: secime ve SPOC listesine bakilmaksizin ana veriye eklenir (kesif FFI sektoru;
    disarida kalirsa efemeris yalnizca eski sektorlerden gelir ve kayar).
    max_sectors=None: SPOC sayisina bakilmaksizin erisilebilen butun sektorler yuklenir (kalan FFI sektorleri "extra" icinde).
    """
    all_sectors, has_dv = list_spoc_sectors(tic)
    ffi, _ = list_spoc_sectors(tic, provenance="TESS-SPOC")
    provenance = "SPOC"
    if not all_sectors:
        all_sectors, ffi, provenance = ffi, [], "TESS-SPOC"
    if not all_sectors:
        raise RuntimeError(f"TIC {tic}: SPOC / TESS-SPOC isik egrisi yok")
    chosen = pick_sectors(all_sectors, max_sectors)
    chosen += [(int(s), u) for s, u in include or [] if int(s) not in {int(c) for c, _ in chosen}]
    parts, crowd, lcs, meta = _load_parts(chosen, period, t0, dur)
    lost = [int(s) for s, _ in include or [] if s not in lcs]
    if lost:
        raise RuntimeError(f"TIC {tic}: kesif sektoru indirilemedi: {lost}")
    if not parts:
        raise RuntimeError(f"TIC {tic}: hicbir sektor indirilemedi")
    t, raw, flux, err, sector = (np.concatenate(x) for x in zip(*parts))
    order = np.argsort(t)
    extra = None
    have = {int(s) for s, _ in all_sectors + chosen}
    fill = [(s, u) for s, u in ffi if int(s) not in have] if max_sectors is None or len(all_sectors) < FFI_FILL_BELOW else []
    fill = pick_sectors(fill, max_sectors)
    loaded = set(lcs)
    if fill:
        xparts, _, xlcs, _ = _load_parts(fill, period, t0, dur)
        loaded |= set(xlcs)
        if xparts:
            xt, xraw, xflux, xerr, xsec = (np.concatenate(x) for x in zip(*xparts))
            extra = {"time": xt, "raw": xraw, "flux": xflux, "flux_err": xerr, "sector": xsec, "sectors": sorted(xlcs)}
    return {
        "time": t[order], "raw": raw[order], "flux": flux[order], "flux_err": err[order], "sector": sector[order],
        "sectors": [s for s, _ in chosen if s in lcs], "n_available": len(all_sectors),
        "all_sectors": [s for s, _ in all_sectors], "uris": dict(chosen),
        "crowdsap": {int(k): (float(v) if v is not None else None) for k, v in crowd.items()},
        "crowdsap_audit": crowdsap_audit(list(crowd.values())), "meta": meta, "has_spoc_dv": has_dv,
        "provenance": provenance, "extra": extra, "extra_sectors": extra["sectors"] if extra else [],
        "missing_sectors": [int(s) for s, _ in chosen + fill if s not in loaded],
    }


def _linear_grid(center, frac, dur, baseline, max_n=20000):
    # Komsu periyotlar arasi faz kaymasi tum veri boyunca < sure / 4
    step = max(dur * center / (4.0 * baseline), 1e-6)
    n = int(min(max_n, max(200, 2 * frac * center / step)))
    return np.linspace(center * (1 - frac), center * (1 + frac), n)


def refine_bls(t, f, e, p0, dur0, aliases=ALIASES, frac=REFINE_FRAC):
    """P0, 2 P0, P0/2 etrafinda ters varyans agirlikli dar BLS. Doner: en guclu cozum + her alias'in ozeti."""
    bls = BoxLeastSquares(t, f, dy=e)
    baseline = float(t.max() - t.min())
    best, summary = None, []
    for a in aliases:
        p = a * p0
        if p * 2 > baseline:
            continue
        durs = np.clip(dur0 * np.array([0.6, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6]), 0.01, 0.2 * p)
        res = bls.power(_linear_grid(p, frac, dur0, baseline), np.unique(durs), objective="snr")
        i = int(np.argmax(res.power))
        sol = {"alias": a, "period": float(res.period[i]), "t0": float(res.transit_time[i]), "duration": float(res.duration[i]),
               "depth": float(res.depth[i]), "depth_err": float(res.depth_err[i]), "snr": float(res.depth_snr[i]), "power": float(res.power[i])}
        summary.append(sol)
        if best is None or sol["power"] > best["power"]:
            best = sol
    if best is None:
        raise RuntimeError("Rafinasyon icin taban cizgisi yetersiz")
    # T0'i verinin ortasina en yakin epoga tasi: P ve T0 hatalari en az korelasyonlu olur
    n_mid = np.round((np.median(t) - best["t0"]) / best["period"])
    best["t0"] += n_mid * best["period"]
    return best, summary


def sector_depths(t, f, sector, period, t0, dur, n_fake=N_FAKE_EPOCHS, seed=0):
    """Sektor basina kutu derinligi. Hata ampirik: ayni periyodik kutu gecis disi rastgele fazlarda (kirmizi gurultu dahil)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in np.unique(sector):
        ts, fs = t[sector == s], f[sector == s]
        inn = transit_mask(ts, period, t0, dur, width=1.0)
        oot = ~transit_mask(ts, period, t0, dur)
        row = {"sector": int(s), "n_transits": int(len(np.unique(np.round((ts[inn] - t0) / period)))), "n_in": int(inn.sum()),
               "depth_ppm": np.nan, "err_ppm": np.nan, "snr": np.nan, "err_method": None}
        if inn.sum() >= 3 and oot.sum() >= 30:
            base = float(np.median(fs[oot]))
            depth = base - float(np.mean(fs[inn]))
            fakes = []
            for d in rng.uniform(2 * dur, period - 2 * dur, n_fake) if period > 4 * dur else []:
                m = transit_mask(ts, period, t0 + d, dur, width=1.0) & oot
                if m.sum() >= 0.5 * inn.sum():
                    fakes.append(base - float(np.mean(fs[m])))
            if len(fakes) >= 20:
                err, method = 1.4826 * float(np.median(np.abs(np.array(fakes) - np.median(fakes)))), "random_epochs"
            else:
                err, method = float(np.std(fs[oot])) / np.sqrt(inn.sum()), "white"
            row.update(depth_ppm=depth * 1e6, err_ppm=err * 1e6, snr=depth / err if err > 0 else np.nan, err_method=method)
        rows.append(row)
    return rows


def sector_consistency(t, f, e, sector, period, t0, dur):
    """En guclu sektor vs digerleri: z testi + digerlerinde tek basina dar BLS (leave-one-out)."""
    rows = sector_depths(t, f, sector, period, t0, dur)
    ok = [r for r in rows if np.isfinite(r["snr"]) and r["err_ppm"] > 0]
    out = {"table": rows, "s_max": None, "depth_max_ppm": None, "snr_max": None, "depth_other_ppm": None,
           "err_other_ppm": None, "snr_other": None, "z": None, "snr_loo": None, "status": "tek_sektor"}
    if len(ok) < 2:
        return out
    rmax = max(ok, key=lambda r: r["snr"])
    others = [r for r in ok if r is not rmax]
    w = np.array([1.0 / r["err_ppm"] ** 2 for r in others])
    d_o = float(np.sum(w * [r["depth_ppm"] for r in others]) / w.sum())
    e_o = float(1.0 / np.sqrt(w.sum()))
    d_m, e_m = rmax["depth_ppm"], rmax["err_ppm"]
    z = (d_m - d_o) / np.sqrt(e_m**2 + e_o**2 + (DEPTH_SYS_FRAC * d_m) ** 2)
    out.update(s_max=rmax["sector"], depth_max_ppm=d_m, snr_max=rmax["snr"], depth_other_ppm=d_o, err_other_ppm=e_o,
               snr_other=d_o / e_o, z=float(z), status="OK")
    sel = np.isin(sector, [r["sector"] for r in others])
    try:
        out["snr_loo"] = refine_bls(t[sel], f[sel], e[sel], period, dur, aliases=(1.0,))[0]["snr"]
    except RuntimeError as ex:
        out["status"] = f"LOO yapilamadi: {ex}"
    return out


def consistency_level(z, loo):
    """Tek kural kaynagi (dossier ve auto_vet). Doner: (None | 'REVIEW' | 'REJECT', neden kodu).

    z >= 3 ve LOO < 4.5 -> REJECT; z >= 3 -> REVIEW; LOO < 5.0 -> REVIEW (diger sektorlerde bagimsiz tekrar yok).
    """
    if z is None:
        return None, ""
    if z >= SECTOR_Z_FLAG:
        return ("REJECT", "single_sector_artifact") if loo is not None and loo < LOO_SNR_REJECT else ("REVIEW", "sector_depth_mismatch")
    if loo is not None and loo < LOO_SNR_REVIEW:
        return "REVIEW", "weak_loo_snr"
    return None, ""


def consistency_flag(sc):
    """Doner: (None | 'REVIEW' | 'REJECT', mesaj). Kural: consistency_level."""
    z, loo = sc.get("z"), sc.get("snr_loo")
    level, code = consistency_level(z, loo)
    if level is None:
        return None, ""
    loo_txt = "yok" if loo is None else f"{loo:.1f}"
    expected = sc["depth_max_ppm"] / sc["err_other_ppm"]
    detail = (f"S{sc['s_max']} {sc['depth_max_ppm']:.0f} ppm ({sc['snr_max']:.1f}σ), "
              f"diger sektorler {sc['depth_other_ppm']:.0f} ± {sc['err_other_ppm']:.0f} ppm ({sc['snr_other']:.1f}σ); "
              f"z={z:.1f}, LOO SNR={loo_txt} (beklenen ~{expected:.1f})")
    title = "Diger sektorlerde bagimsiz tekrar yok: " if code == "weak_loo_snr" else "Tek-sektor artefakti suphesi: "
    return level, title + detail


def blind_bls(t, f, e, pmin=0.5, pmax=11.0):
    """Parametre bilinmiyorsa tek sektor hizli BLS (log periyot izgarasi)."""
    pmax = min(pmax, (t.max() - t.min()) / 2.2)
    periods = np.geomspace(pmin, pmax, 5000)
    durs = np.geomspace(0.02, 0.25, 12)
    res = BoxLeastSquares(t, f, dy=e).power(periods, durs)
    i = int(np.argmax(res.power))
    return float(res.period[i]), float(res.transit_time[i]), float(res.duration[i])
