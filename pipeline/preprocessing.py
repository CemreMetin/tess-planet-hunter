import os
import time
import tempfile
import requests
import numpy as np
import lightkurve as lk
from astroquery.mast import Observations

Observations.TIMEOUT = 60
MAST_DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"
DV_SUFFIXES = ("_dvt.fits", "_dvr.xml", "_dvr.pdf", "_dvs.pdf", "_dvm.pdf")


COLLECTION = {"SPOC": "TESS", "TESS-SPOC": "HLSP"}  # TESS-SPOC FFI egrileri HLSP koleksiyonunda


def query_lc_products(provenance="SPOC", max_retries=3, **criteria):
    """MAST isik egrisi urunleri (SPOC: 120 s hedef; TESS-SPOC: 200/600/1800 s FFI).

    Doner: (rows, dv_tics); rows = [(tic, sektor, uri, exptime_s)], dv_tics = SPOC DV (TCE) urunu gorulen TIC'ler.
    """
    for attempt in range(1, max_retries + 1):
        try:
            obs = Observations.query_criteria(obs_collection=COLLECTION[provenance], provenance_name=provenance,
                                              dataproduct_type="timeseries", **criteria)
            break
        except Exception as e:
            print(f"MAST sorgu uyarisi ({provenance}, deneme {attempt}/{max_retries}): {e}")
            if attempt == max_retries:
                raise
            time.sleep(2 * attempt)
    rows, dv_tics = [], set()
    for row in obs:
        tic = str(row["target_name"]).strip().lstrip("0")
        url = str(row["dataURL"]) if row["dataURL"] else ""
        if tic and url.endswith(DV_SUFFIXES):
            dv_tics.add(tic)
        # "_lc.fits": SPOC 120 s ve TESS-SPOC; 20 s urunler "-a_fast-lc.fits" ile biter
        if tic and url.endswith("_lc.fits") and row["sequence_number"] is not np.ma.masked:
            exp = row["t_exptime"]
            rows.append((tic, int(row["sequence_number"]), url, float(exp) if exp is not np.ma.masked else np.nan))
    return rows, dv_tics


def fetch_spoc_urls(tic_ids, chunk_size=25, max_retries=3):
    """TIC listesi icin SPOC *_lc.fits URL'leri (kucuk parca + retry). Her TIC icin en erken sektor (deterministik).

    Doner: (url_map, dv_tics).
    """
    best, dv_tics = {}, set()
    tic_strs = [str(t).strip() for t in tic_ids]
    for i in range(0, len(tic_strs), chunk_size):
        try:
            rows, dv = query_lc_products("SPOC", max_retries, target_name=tic_strs[i : i + chunk_size])
        except Exception:
            continue
        dv_tics |= dv
        for tic, seq, url, _ in rows:
            key = (seq, url)  # MAST satir sirasi degisse de ayni dosya secilir
            if tic not in best or key < best[tic]:
                best[tic] = key
    return {tic: key[1] for tic, key in best.items()}, dv_tics


def clean_lightcurve(lc):
    """Sonlu time/flux ve flux_err > 0 olan kadanslari tutar (kalite maskesi okuma sirasinda uygulanir)."""
    t = np.asarray(lc.time.value, dtype=np.float64)
    f = np.asarray(lc.flux.value, dtype=np.float64)
    e = np.asarray(lc.flux_err.value, dtype=np.float64)
    return lc[np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0)]


def download_lightcurve_from_uri(data_uri, timeout=25):
    """Tek MAST FITS dosyasi -> temiz LightCurve. quality_bitmask="hard": momentum dump ve sacilan isik dahil atilir."""
    return clean_lightcurve(read_lightcurve_from_uri(data_uri, timeout, "hard"))


def read_lightcurve_from_uri(data_uri, timeout=25, quality_bitmask="hard"):
    """Indirir, okur (temizlemeden), gecici dosyayi siler. "none": QUALITY dizisi (Desat zamanlari) korunur."""
    resp = requests.get(MAST_DOWNLOAD_URL, params={"uri": data_uri}, timeout=timeout)
    resp.raise_for_status()

    fd, tmp_path = tempfile.mkstemp(suffix=".fits")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(resp.content)
        return lk.read(tmp_path, quality_bitmask=quality_bitmask)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def get_binned_views(time, flux, period, t0, duration_days):
    """Faz katlamali global (201) ve lokal (61) gorunumleri AstroNet standardinda uretir.

    Cikti dizileri medyan=0, gecis dibi~=-1 olacak sekilde normalize edilir.
    """
    time = np.asarray(time, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)

    valid = np.isfinite(time) & np.isfinite(flux)
    time = time[valid]
    flux = flux[valid]

    if len(time) < 10 or period <= 0:
        return np.zeros(201, dtype=np.float32), np.zeros(61, dtype=np.float32)

    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    sort_idx = np.argsort(phase)
    p_sorted = phase[sort_idx]
    f_sorted = flux[sort_idx]

    g_view = _bin_series(p_sorted, f_sorted, -0.5, 0.5, 201)

    half_phase_window = min(0.5, max((2.0 * duration_days) / period, 0.02))
    local_mask = np.abs(p_sorted) <= half_phase_window
    p_loc = p_sorted[local_mask]
    f_loc = f_sorted[local_mask]

    if len(p_loc) >= 3:
        l_view = _bin_series(p_loc, f_loc, -half_phase_window, half_phase_window, 61)
    else:
        l_view = np.full(61, np.median(f_sorted), dtype=np.float64)

    g_view = g_view - np.median(g_view)
    l_view = l_view - np.median(l_view)

    # AstroNet standardi: gecis dibini ~ -1.0 olcegine getir (ham derinlik skalerde korunur)
    scale = max(abs(float(np.min(l_view))), abs(float(np.min(g_view))), 1e-6)
    g_view = np.clip(g_view / scale, -2.0, 2.0)
    l_view = np.clip(l_view / scale, -2.0, 2.0)

    return g_view.astype(np.float32), l_view.astype(np.float32)


def _bin_series(x, y, xmin, xmax, n_bins):
    edges = np.linspace(xmin, xmax, n_bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)

    binned = np.full(n_bins, np.nan, dtype=np.float64)
    for i in range(n_bins):
        mask = idx == i
        if np.any(mask):
            binned[i] = np.median(y[mask])

    finite = np.isfinite(binned)
    if np.sum(finite) >= 2:
        grid = np.arange(n_bins)
        binned[~finite] = np.interp(grid[~finite], grid[finite], binned[finite])
    elif np.any(finite):
        binned[~finite] = binned[finite][0]
    else:
        binned[:] = 1.0

    return binned
