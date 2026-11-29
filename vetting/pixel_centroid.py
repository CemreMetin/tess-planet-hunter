"""B5 — Bagimsiz piksel merkezi: SPOC TPF fark goruntusu (gecis disi - gecis ici) agirlik merkezi.

Temel yol yalnizca numpy + lightkurve TPF kullanir (centroid_method="diff_image_flux_weighted").
exovetter Centroid kuruluysa ek bilgi olarak calistirilir; basarisizligi ana sonucu etkilemez.
"""
import numpy as np

TESS_PIX_ARCSEC = 21.0
N_BOOT = 200
OFFSET_SIGMA = 3.0
OFFSET_MIN_ARCSEC = 2.0  # TESS pikselinin ~1/10'u: bundan kucuk kaymalar sistematik seviyesinde


def _phase(t, period, t0):
    return ((t - t0 + 0.5 * period) % period) - 0.5 * period


def transit_windows(t, period, t0, dur):
    """Gecis ici (|dt| < 0.4 sure) ve yakin gecis disi (1 - 2.5 sure) maskeleri ve epok numaralari."""
    dt = _phase(t, period, t0)
    epochs = np.round((t - t0) / period)
    in_tr = np.abs(dt) < 0.4 * dur
    out_tr = (np.abs(dt) > 1.0 * dur) & (np.abs(dt) < 2.5 * dur)
    return in_tr, out_tr, epochs


def flux_weighted_centroid(img, around=None):
    """Pozitif piksellerin akiyla agirlikli (sutun, satir) merkezi; en parlak pikselin (ya da around=(sutun, satir)) 5x5 cevresinde."""
    img = np.nan_to_num(np.asarray(img, dtype=float))
    if around is None:
        r0, c0 = np.unravel_index(np.argmax(img), img.shape)
    else:
        c0, r0 = int(round(around[0])), int(round(around[1]))
    rows, cols = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    box = (np.abs(rows - r0) <= 2) & (np.abs(cols - c0) <= 2)
    w = np.where(box & (img > 0), img, 0.0)
    if w.sum() <= 0:
        return np.nan, np.nan
    return float((w * cols).sum() / w.sum()), float((w * rows).sum() / w.sum())


def difference_images(cube, in_tr, out_tr):
    mean_out = np.nanmean(cube[out_tr], axis=0)
    diff = mean_out - np.nanmean(cube[in_tr], axis=0)
    return mean_out, diff


def difference_centroid(t, cube, period, t0, dur, target_colrow=None, n_boot=N_BOOT, seed=0):
    """Fark goruntusu merkezi vs hedef konumu; hata gecis epoklari uzerinden bootstrap.

    target_colrow verilmezse gecis disi ortalama goruntunun merkezi hedef kabul edilir.
    Doner: dict(offset_arcsec, sigma_arcsec, significance, diff_col, diff_row, target_col, target_row, images...).
    """
    in_tr, out_tr, epochs = transit_windows(t, period, t0, dur)
    if in_tr.sum() < 5 or out_tr.sum() < 10:
        return {"status": "FAILED: yetersiz gecis ici/disi kadans"}
    mean_out, diff = difference_images(cube, in_tr, out_tr)
    dc, dr = flux_weighted_centroid(diff)
    # Gecis disi merkez hedef cevresinde: TPF kenarindaki parlak bir yildiz merkezi cekmesin
    oc, orow = flux_weighted_centroid(mean_out, around=target_colrow)
    tc, tr = target_colrow if target_colrow is not None else (oc, orow)

    rng = np.random.default_rng(seed)
    ep = np.unique(epochs[in_tr])
    boots = []
    for _ in range(n_boot if len(ep) >= 2 else 0):
        pick = rng.choice(ep, size=len(ep), replace=True)
        sel = np.isin(epochs, pick)
        # Tekrarlanan epoklarin agirligi: her secilen epoga ait kadanslar kac kez secildiyse o kadar sayilir
        w = np.array([np.sum(pick == e) for e in epochs[sel]], dtype=float)
        sub_in, sub_out = in_tr[sel], out_tr[sel]
        c = cube[sel]
        if sub_in.sum() == 0 or sub_out.sum() == 0:
            continue
        d = (np.tensordot(w[sub_out], c[sub_out], axes=1) / w[sub_out].sum()
             - np.tensordot(w[sub_in], c[sub_in], axes=1) / w[sub_in].sum())
        boots.append(flux_weighted_centroid(d))
    boots = np.array(boots) if boots else np.empty((0, 2))
    offset_pix = float(np.hypot(dc - tc, dr - tr))
    # Bootstrap merkez dagiliminin iki eksen ortalama standart sapmasi
    sigma_pix = float(np.nanstd(boots, axis=0, ddof=1).mean()) if len(boots) >= 10 else np.nan
    off_as, sig_as = offset_pix * TESS_PIX_ARCSEC, sigma_pix * TESS_PIX_ARCSEC
    signif = off_as / sig_as if sig_as > 0 else np.nan
    return {
        "status": "OK", "centroid_method": "diff_image_flux_weighted",
        "diff_col": dc, "diff_row": dr, "oot_col": oc, "oot_row": orow, "target_col": float(tc), "target_row": float(tr),
        "offset_arcsec": round(off_as, 2), "sigma_arcsec": round(sig_as, 2) if np.isfinite(sig_as) else None,
        "significance": round(float(signif), 2) if np.isfinite(signif) else None,
        "n_transits": int(len(ep)), "n_boot": int(len(boots)),
        "offset_flag": bool(np.isfinite(signif) and signif > OFFSET_SIGMA and off_as > OFFSET_MIN_ARCSEC),
        "mean_image": mean_out, "diff_image": diff,
    }


def download_tpf(tic, sector):
    import lightkurve as lk
    sr = lk.search_targetpixelfile(f"TIC {tic}", sector=int(sector), author="SPOC", exptime=120)
    if len(sr) == 0:
        raise RuntimeError(f"TIC {tic} S{sector}: SPOC TPF yok")
    return sr[0].download(quality_bitmask="hard")


def pixel_centroid(tic, sector, ra, dec, period, t0, dur):
    """Birincil sektorun TPF'i ile bagimsiz centroid. Hic bir durumda istisna firlatmaz."""
    try:
        tpf = download_tpf(tic, sector)
    except Exception as e:
        return {"status": f"FAILED: TPF indirilemedi ({type(e).__name__}: {str(e)[:120]})", "sector": int(sector)}
    t = np.asarray(tpf.time.value, dtype=float)
    cube = np.asarray(tpf.flux.value, dtype=float)
    good = np.isfinite(t) & np.isfinite(cube).any(axis=(1, 2))
    t, cube = t[good], cube[good]
    try:
        col, row = tpf.wcs.all_world2pix([[ra, dec]], 0)[0]
        target = (float(col), float(row))
    except Exception:
        target = None
    res = difference_centroid(t, cube, period, t0, dur, target_colrow=target)
    res["sector"] = int(sector)
    res["target_from"] = "wcs" if target is not None else "oot_centroid"
    res["tpf_column"], res["tpf_row"] = int(tpf.column), int(tpf.row)
    res["exovetter_centroid"] = _exovetter_centroid(tpf, period, t0, dur)
    return res


def _exovetter_centroid(tpf, period, t0, dur):
    try:
        import astropy.units as u
        from exovetter.tce import Tce
        from exovetter.vetters import Centroid
        from exovetter import const as exo_const
        tce = Tce(period=period * u.day, epoch=t0 * u.day, epoch_offset=0 * u.day, duration=dur * 24 * u.hr, depth=1000 * exo_const.ppm)
        m = Centroid(diff_plots=False, centroid_plots=False).run(tce, tpf, plot=False)
        keep = {k: (float(v) if np.isscalar(v) and np.isfinite(v) else str(v)[:80]) for k, v in m.items() if np.isscalar(v)}
        return {"status": "OK", **keep}
    except Exception as e:
        return {"status": f"unavailable: {type(e).__name__}: {str(e)[:120]}"}
