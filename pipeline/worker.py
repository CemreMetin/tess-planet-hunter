import os
import csv
import gc
import time
import datetime
import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares
from wotan import flatten as wotan_flatten
from pipeline.vetos import run_analytical_vetos, MAX_DUTY_CYCLE
from lightkurve.utils import TessQualityFlags
from pipeline.preprocessing import (
    get_binned_views, fetch_spoc_urls, download_lightcurve_from_uri, read_lightcurve_from_uri, clean_lightcurve, _bin_series,
)
from pipeline.injection import (
    is_injection_target, run_injections, run_single_transit_injections, INJECTION_LOG_COLUMNS, ST_INJECTION_LOG_COLUMNS,
    INJECTION_MIN_REMAINING_SEC,
)
from pipeline import single_transit
from pipeline.state import (
    half_day_seed, batch_output_path, load_seen_state, save_seen_state,
    is_seen, pop_retry_items, record_scan_outcome,
)

try:
    from altaipony.flarelc import FlareLightCurve
    HAS_ALTAIPONY = True
except Exception:
    HAS_ALTAIPONY = False

DATA_DIR = "data"
PENDING_DIR = "pending_candidates"
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "300"))
# GitHub job timeout 45 dk; kurulum + commit icin pay birak, yoksa iptal edilen gece tum isi kaybeder
MAX_RUNTIME_SEC = float(os.environ.get("MAX_RUNTIME_MIN", "35")) * 60.0

MIN_PERIOD_DAYS = 0.5
MAX_PERIOD_DAYS = 11.0  # Tek sektor (~27 gun) icinde en az 2-3 gecis gormek icin
N_PERIODS = 5000  # Log-uniform: her periyotta faz kaymasi ~0.017 g (< en kisa sure)
DURATION_GRID = np.geomspace(0.02, 0.25, 16)  # 0.5 - 6 saat
SDE_THRESHOLD = 7.0
MAX_FLARE_FRACTION = 0.10  # Bundan fazlasi "flare" ise sahte tespit: maskeleme atlanir
TRANSIT_MASK_WIDTH = 3.0  # Ikinci geciste maskelenen pencere = 3 x sure (+-1.5 x sure)
PASS1_WINDOW_DAYS = 0.75  # Biweight; en uzun izgara suresinin (6 s) 3 kati
PASS2_WINDOW_FACTOR = 6.0  # Pencere = 2 x maske genisligi: merkezin iki yaninda maskesiz taban kalir
# QUEUE=v4: TESS-SPOC FFI M/K kuyrugu + Track B; ciktilar ayri dosyalarda (v3 gecmisine dokunulmaz)
QUEUE = os.environ.get("QUEUE", "v3")
# batch npz'e yazilir: v1 maskesiz savgol, v2 maskeli savgol, v3 maskeli biweight, v4 + tek gecis (Track B)
PIPELINE_VERSION = "v4" if QUEUE == "v4" else "v3"
FLARE_MIN_RUN_MIN = 10.0  # AltaiPony N3: en az bu sure kadar ardisik nokta (120 s'de 5, 200 s'de 3)
ST_VIEW_HALF_DAYS = 1.5
ST_VIEW_BINS = 301

SCAN_LOG_COLUMNS = [
    "tic_id", "status", "sde", "period", "t0", "duration_h", "depth_ppm", "sector", "has_spoc_dv",
    "n_points", "noise_ppm", "data_uri", "pipeline_version", "run_utc", "reason",
]
ST_LOG_FIELDS = ["status", "t_mid", "dur_h", "depth_ppm", "ses", "ses_inv", "ses_2nd", "n_strong", "rp_rearth",
                 "ses_drop2", "sym_z", "step_z", "sap_ratio", "bkg_z", "dur_max_h", "tag"]
SCAN_LOG_COLUMNS_V4 = SCAN_LOG_COLUMNS + ["st_" + k for k in ST_LOG_FIELDS]
ST_CANDIDATE_COLUMNS = ["tic_id", "sector", "data_uri"] + ["st_" + k for k in ST_LOG_FIELDS] + ["r_star", "teff", "pipeline_version", "run_utc"]


def _safe_float(val, default):
    try:
        if val is None:
            return default
        f = float(val)
        return f if np.isfinite(f) and f > 0 else default
    except Exception:
        return default


def _detect_and_mask_flares(lc, tic_str, flares_csv):
    """AltaiPony ile flare maskeler. Doner: (lc, not). Hata ya da asiri maskede ust-uc kirpmaya duser."""
    fallback = lambda note: (lc.remove_outliers(sigma_upper=3.5, sigma_lower=np.inf), note)
    if not HAS_ALTAIPONY:
        return fallback("no_altaipony")

    try:
        flux_err = lc.flux_err if getattr(lc, "flux_err", None) is not None else None
        flc = FlareLightCurve(time=lc.time, flux=lc.flux, flux_err=flux_err)
        detrended = flc.detrend("savgol")
        if isinstance(detrended, tuple):
            detrended = detrended[0]
        # Konservatif esikler: 4 sigma, en az ~10 dk ardisik nokta (kadanstan)
        cadence_min = float(np.median(np.diff(np.asarray(lc.time.value, dtype=np.float64)))) * 1440.0
        detrended = detrended.find_flares(N1=4, N2=4, N3=max(3, int(round(FLARE_MIN_RUN_MIN / cadence_min))))
        flares_df = getattr(detrended, "flares", None)
        if flares_df is None or flares_df.empty:
            return lc, ""

        clean_mask = np.ones(len(lc), dtype=bool)
        t = lc.time.value
        for _, row in flares_df.iterrows():
            tstart, tstop = row.get("tstart", None), row.get("tstop", None)
            if tstart is not None and tstop is not None:
                clean_mask[(t >= float(tstart) - 0.01) & (t <= float(tstop) + 0.01)] = False

        frac = 1.0 - clean_mask.mean()
        if frac > MAX_FLARE_FRACTION:
            # Titresen/pulsasyon yapan yildiz: yuzlerce "flare" gercek transitleri de silerdi
            return fallback(f"flare_mask_skipped(n={len(flares_df)},frac={frac:.2f})")

        if flares_csv:
            flares_df = flares_df.copy()
            flares_df.insert(0, "tic_id", tic_str)
            write_header = not os.path.exists(flares_csv) or os.path.getsize(flares_csv) == 0
            flares_df.to_csv(flares_csv, mode="a", header=write_header, index=False)
        return lc[clean_mask], ""
    except Exception as e:
        return fallback(f"altaipony_error({type(e).__name__})")


def _flatten(lc, window_days, mask=None):
    # Zaman pencereli biweight: kadans bosluklarindan bagimsiz; mask=True noktalar trend fitine girmez
    flux = wotan_flatten(
        np.asarray(lc.time.value, dtype=np.float64), np.asarray(lc.flux.value, dtype=np.float64),
        method="biweight", window_length=window_days, break_tolerance=0.5, edge_cutoff=0.25, cval=5.0, mask=mask,
    )
    flat = lc.copy()
    flat.flux = flux
    flat = flat[np.isfinite(flux)].remove_outliers(sigma_lower=np.inf, sigma_upper=5.0)
    t = np.asarray(flat.time.value, dtype=np.float64)
    f = np.asarray(flat.flux.value, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(f)
    return t[valid], f[valid]


def _constrained_bls(t, f, max_period):
    """BLS; her periyotta yalnizca duty cycle < MAX_DUTY_CYCLE olan sureler denenir.

    Fiziksel olmayan genis kutular (yildiz degiskenligi) gercek bir gecisin tepesini calamaz.
    Doner: periods, power, durations, t0s, max_dur (her periyotta izin verilen en uzun sure).
    """
    periods = np.geomspace(MIN_PERIOD_DAYS, max_period, N_PERIODS)
    n_allowed = np.searchsorted(DURATION_GRID, MAX_DUTY_CYCLE * periods, side="left")
    power = np.full(len(periods), np.nan)
    durations = np.full(len(periods), np.nan)
    t0s = np.full(len(periods), np.nan)

    bls = BoxLeastSquares(t, f)
    for k in np.unique(n_allowed):
        if k == 0:
            continue
        sel = n_allowed == k
        res = bls.power(periods[sel], DURATION_GRID[:k])
        power[sel] = res.power
        durations[sel] = res.duration
        t0s[sel] = res.transit_time
    max_dur = DURATION_GRID[np.maximum(n_allowed - 1, 0)]
    return periods, power, durations, t0s, max_dur


def _finite_or(val, default):
    v = _safe_float(val, np.nan)
    return v if np.isfinite(v) else default


def _track_b(lc, r_star, logg, dumps):
    """Flare maskeli egride tek gecis aramasi (genis pencere, ayri detrend). Doner: single_transit.search sonucu + view."""
    t = np.asarray(lc.time.value, dtype=np.float64)
    f = np.asarray(lc.flux.value, dtype=np.float64)
    dmax = single_transit.duration_grid(r_star, logg)[-1] / 24.0
    flat = single_transit.detrend(t, f, dmax)
    sap = bkg = None
    if "sap_flux" in lc.colnames:
        s = np.asarray(lc.sap_flux.value, dtype=np.float64)
        sap = single_transit.detrend(t, s / np.nanmedian(s), dmax)
    if "sap_bkg" in lc.colnames:
        bkg = np.asarray(lc.sap_bkg.value, dtype=np.float64)
    res = single_transit.search(t, flat, r_star=r_star, logg=logg, sap=sap, bkg=bkg, dumps=dumps)
    if res["status"] == "st_candidate":
        near = np.isfinite(flat) & (np.abs(t - res["t_mid"]) < ST_VIEW_HALF_DAYS)
        res["view"] = _bin_series(t[near] - res["t_mid"], flat[near], -ST_VIEW_HALF_DAYS, ST_VIEW_HALF_DAYS, ST_VIEW_BINS)
    return res


def analyze_lightcurve(lc, tic_str, flares_csv=None, star=None, dumps=None, single_transit_search=False, periodic=True):
    """Tek isik egrisini isler. Doner: scan_log alanlari + aday ise views/scalars, EB ise eb_row.

    star: kuyruktan TIC v8 rad/teff/logg (FITS basligindan onceliklidir). single_transit_search: Track B, sonuc out["st"].
    periodic=False: yalnizca Track B (tek gecis FLTI icin, BLS maliyeti olmadan).
    """
    meta = getattr(lc, "meta", {}) or {}
    sector = meta.get("SECTOR")
    out = {
        "tic_id": tic_str, "status": "", "sde": np.nan, "period": np.nan, "t0": np.nan, "duration_h": np.nan,
        "depth_ppm": np.nan, "sector": int(sector) if sector is not None else "", "n_points": "", "noise_ppm": np.nan,
        "reason": "",
    }
    star = star or {}
    r_star = _finite_or(star.get("rad"), _safe_float(meta.get("RADIUS"), 1.0))
    teff = _finite_or(star.get("teff"), _safe_float(meta.get("TEFF"), 5500.0))
    logg = _finite_or(star.get("logg"), _finite_or(meta.get("LOGG"), None))

    lc = lc.remove_nans().normalize()
    if len(lc) < 200:
        return {**out, "status": "too_few_points", "reason": f"n={len(lc)}"}

    lc, flare_note = _detect_and_mask_flares(lc, tic_str, flares_csv)
    notes = [flare_note] if flare_note else []
    if len(lc) < 200:
        return {**out, "status": "too_few_points", "reason": ";".join(notes + [f"n={len(lc)} after flares"])}

    if single_transit_search:
        try:
            out["st"] = _track_b(lc, r_star, logg, dumps)
        except Exception as e:  # Track B hatasi Track A'yi durdurmamali
            out["st"] = {"status": "st_error", "tag": f"{type(e).__name__}: {e}"[:120]}
    if not periodic:
        return {**out, "status": "track_b_only"}

    # Gecis 1: kaba duzlestirme -> BLS efemerisi
    t, f = _flatten(lc, PASS1_WINDOW_DAYS)
    if len(t) < 200:
        return {**out, "status": "too_few_points", "reason": ";".join(notes + [f"n={len(t)} after flatten"])}
    # Ilk duzlestirme sonrasi robust gurultu (MAD -> sigma); injection-recovery normalizasyonu icin
    out.update(n_points=len(t), noise_ppm=round(1.4826 * float(np.median(np.abs(f - np.median(f)))) * 1e6, 1))

    max_p = min(MAX_PERIOD_DAYS, (t.max() - t.min()) / 2.2)
    if max_p <= 0.6:
        return {**out, "status": "short_baseline", "reason": ";".join(notes + [f"span={t.max() - t.min():.1f}d"])}

    periods, power, durations, t0s, max_dur = _constrained_bls(t, f, max_p)
    std_p = float(np.nanstd(power))
    if not std_p > 0:
        return {**out, "status": "error", "reason": ";".join(notes + ["flat periodogram"])}

    best = int(np.nanargmax(power))
    sde = float((power[best] - np.nanmean(power)) / std_p)
    p_best, t0_best, dur_best = float(periods[best]), float(t0s[best]), float(durations[best])
    out.update(sde=round(sde, 2), period=round(p_best, 5), t0=round(t0_best, 5), duration_h=round(dur_best * 24.0, 3))
    dur_note = f"dur={dur_best * 24:.2f}h"

    if sde < SDE_THRESHOLD:
        return {**out, "status": "sde_low", "reason": ";".join(notes + [dur_note])}

    edges = []
    if best in (0, len(periods) - 1):
        edges.append(f"period_edge P={p_best:.3f}")
    # astropy sureyi bin katina yuvarlar: en yakin izgara degerine esle.
    # Ust kenar = o periyotta izin verilen en uzun sure: kutu duty limitine yaslaniyorsa sinyal daha genis.
    grid_dur = DURATION_GRID[int(np.argmin(np.abs(np.log(DURATION_GRID / dur_best))))]
    if grid_dur <= DURATION_GRID[0] or grid_dur >= max_dur[best]:
        edges.append(f"duration_edge {dur_note}")
    if edges:
        return {**out, "status": "veto_grid_edge", "reason": ";".join(notes + edges)}

    # Gecis 2: gecis penceresi maskeli duzlestirme -> derinlik, Rp, gorunumler.
    # Dinamik pencere maskenin iki kati: uzun gecislerde (TOI-407) trend maskenin altinda tabandan kestirilir.
    transit_mask = lc.create_transit_mask(period=p_best, transit_time=t0_best, duration=TRANSIT_MASK_WIDTH * dur_best)
    t, f = _flatten(lc, max(PASS1_WINDOW_DAYS, PASS2_WINDOW_FACTOR * dur_best), mask=transit_mask)

    passed, reason, metrics = run_analytical_vetos(t, f, p_best, t0_best, dur_best, r_star)
    if "depth" in metrics:
        out["depth_ppm"] = round(metrics["depth"] * 1e6, 1)
    notes.append(dur_note)

    if not passed:
        out.update(status=f"veto_{metrics.get('veto', 'other')}", reason=";".join([reason] + notes + ([metrics["fa_note"]] if "fa_note" in metrics else [])))
        if metrics.get("type") == "EB":
            out["eb_row"] = {
                "tic_id": tic_str,
                "period": round(p_best, 5),
                "depth": round(metrics.get("depth", 0.0), 6),
                "rp_jup": round(metrics.get("rp", 0.0), 3),
                "reason": reason,
            }
        return out

    g_view, l_view = get_binned_views(t, f, p_best, t0_best, dur_best)
    out.update(
        status="candidate",
        reason=";".join(notes + [f"rp={metrics['rp']:.2f}RJ", metrics["fa_note"], metrics["puls_note"]]),
        g_view=g_view,
        l_view=l_view,
        scalars=[p_best, metrics["depth"], metrics["rp"], r_star, teff, dur_best * 24.0],
    )
    return out


def migrate_csv_columns(path, columns):
    """CSV basligi `columns` degilse eski satirlari kaybetmeden yeni basliga tasir (eksik alanlar bos)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, newline="") as fh:
        header = next(csv.reader(fh), [])
    if header == list(columns):
        return
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.reindex(columns=list(columns) + [c for c in df.columns if c not in columns], fill_value="").to_csv(path, index=False)


def _append_csv(path, row, columns):
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", restval="")
        if write_header:
            w.writeheader()
        w.writerow(row)


def process_batch(batch_size=None):
    started = time.monotonic()
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PENDING_DIR, exist_ok=True)

    limit = batch_size if batch_size is not None else BATCH_SIZE
    v4 = QUEUE == "v4"
    sfx = "_v4" if v4 else ""
    cursor_file = os.path.join(DATA_DIR, f"cursor{sfx}.txt")
    queue_file = os.path.join(DATA_DIR, "tic_queue_v4.csv" if v4 else "tic_queue.txt")
    flares_csv = os.path.join(DATA_DIR, f"flares{sfx}.csv")
    eb_csv = os.path.join(DATA_DIR, f"eclipsing_binaries{sfx}.csv")
    scan_log = os.path.join(DATA_DIR, f"scan_log{sfx}.csv")
    injection_log = os.path.join(DATA_DIR, f"injection_log{sfx}.csv")
    st_csv = os.path.join(DATA_DIR, "single_transit_candidates.csv")
    st_injection_log = os.path.join(DATA_DIR, "st_injection_log.csv")
    scan_columns = SCAN_LOG_COLUMNS_V4 if v4 else SCAN_LOG_COLUMNS

    start_idx = int(open(cursor_file).read().strip()) if os.path.exists(cursor_file) else 0
    if not os.path.exists(queue_file):
        print(f"Kuyruk dosyasi bulunamadi: {queue_file}")
        return

    utc_now = datetime.datetime.now(datetime.timezone.utc)
    run_seed = half_day_seed(utc_now)
    seen_path = os.path.join(DATA_DIR, "seen_tics.json")
    seen_state = load_seen_state(seen_path)
    retry_items = pop_retry_items(seen_state) if v4 else []

    if v4:
        queue = pd.read_csv(queue_file, dtype=str, keep_default_na=False)
        queue_rows = queue.iloc[start_idx : start_idx + limit].to_dict("records")
        work_items = [(True, r) for r in retry_items] + [(False, r) for r in queue_rows]
        batch_tics = [r["tic_id"] for _, r in work_items]
        stars = {r["tic_id"]: {k: _safe_float(r.get(k), np.nan) for k in ("rad", "teff", "logg")} for _, r in work_items}
    else:
        all_tics = [line.strip() for line in open(queue_file) if line.strip()]
        batch_tics = all_tics[start_idx : start_idx + limit]
        work_items = [(False, {"tic_id": t}) for t in batch_tics]
        stars = {}

    if not work_items:
        print("Kuyruk tamamlandi veya bos.")
        return

    migrate_csv_columns(scan_log, scan_columns)
    migrate_csv_columns(injection_log, INJECTION_LOG_COLUMNS)
    run_utc = utc_now.isoformat(timespec="seconds")
    print(f"Kosu basliyor | seed={run_seed} | retry={len(retry_items)} | kuyruk={len(work_items) - len(retry_items)}")

    if v4:
        # Kuyruk TESS-SPOC uri'sini zaten tasir: gecelik MAST URL sorgusu yok (satir basina; ayni TIC birden cok sektorde olabilir)
        url_map, dv_tics = {}, set()
        batch_uris = [r.get("data_uri", "") for _, r in work_items]
    else:
        print(f"MAST'tan {len(batch_tics)} hedef icin SPOC FITS adresleri toplu cekiliyor...")
        url_map, dv_tics = fetch_spoc_urls(batch_tics)
        print(f"Indirilecek SPOC hedef sayisi: {len(url_map)} | SPOC DV (TCE) gorulen: {len(dv_tics)}")
    st_tics, st_views, st_t_mid, st_sector, st_uri = [], [], [], [], []

    collected_tics, collected_g, collected_l, collected_scalars, collected_sde = [], [], [], [], []
    collected_t0, collected_sector, collected_uri, collected_dv = [], [], [], []
    status_counts = {}
    n_done = 0
    n_queue_done = 0
    n_injected = 0

    for idx, (is_retry, item_meta) in enumerate(work_items):
        tic_str = item_meta["tic_id"]
        item_sector = item_meta.get("sector", "")
        if time.monotonic() - started > MAX_RUNTIME_SEC:
            if is_retry:
                # Zaman biterse kalan retry hedeflerini geri kuyruga koy (asla kaybolmasin)
                for rem_retry, rem_meta in work_items[idx:]:
                    if rem_retry:
                        record_scan_outcome(seen_state, rem_meta["tic_id"], "download_fail", rem_meta.get("sector", ""), rem_meta)
            print(f"Zaman butcesi doldu ({MAX_RUNTIME_SEC / 60:.0f} dk): {n_done}/{len(work_items)} yildiz islendi.")
            break
        n_done += 1
        if not is_retry:
            n_queue_done += 1
        if not is_retry and is_seen(seen_state, tic_str, item_sector):
            status_counts["skipped_seen"] = status_counts.get("skipped_seen", 0) + 1
            continue

        lc = None
        dumps = None
        data_uri = batch_uris[idx] if v4 else url_map.get(tic_str)
        if not data_uri:
            row = {"tic_id": tic_str, "status": "no_spoc_url"}
        else:
            try:
                if v4:
                    # Maskesiz oku: Desat (momentum dump) zamanlari Track B icin saklanir, hard maske kodda uygulanir
                    raw = read_lightcurve_from_uri(data_uri, timeout=25, quality_bitmask="none")
                    q = np.asarray(raw.quality.value, dtype=int)
                    dumps = single_transit.dump_times(raw.time.value, q)
                    lc = clean_lightcurve(raw[(q & TessQualityFlags.HARD_BITMASK) == 0])
                    raw = None
                else:
                    lc = download_lightcurve_from_uri(data_uri, timeout=25)
                row = analyze_lightcurve(lc, tic_str, flares_csv, star=stars.get(tic_str), dumps=dumps, single_transit_search=v4) \
                    if lc is not None else {"tic_id": tic_str, "status": "download_fail"}
            except Exception as e:
                stage = "download_fail" if "requests" in type(e).__module__ else "error"
                row = {"tic_id": tic_str, "status": stage, "reason": f"{type(e).__name__}: {e}"[:200]}
            finally:
                gc.collect()

        if row["status"] == "candidate":
            collected_tics.append(tic_str)
            collected_g.append(row["g_view"])
            collected_l.append(row["l_view"])
            collected_scalars.append(row["scalars"])
            collected_sde.append(row["sde"])
            collected_t0.append(row["t0"])
            collected_sector.append(row["sector"] if row["sector"] != "" else -1)
            collected_uri.append(data_uri)
            collected_dv.append(tic_str in dv_tics)
            print(f"[ADAY] TIC {tic_str} | P={row['period']:.3f}g | SDE={row['sde']:.1f} | {row['reason']}")
        if "eb_row" in row:
            write_header = not os.path.exists(eb_csv) or os.path.getsize(eb_csv) == 0
            pd.DataFrame([row["eb_row"]]).to_csv(eb_csv, mode="a", header=write_header, index=False)

        row.update(data_uri=data_uri or "", has_spoc_dv=tic_str in dv_tics if not v4 else "", pipeline_version=PIPELINE_VERSION, run_utc=run_utc)
        st = row.get("st") or {}
        row.update({"st_" + k: st.get(k, "") for k in ST_LOG_FIELDS})
        if st.get("status") == "st_candidate":
            _append_csv(st_csv, {**row, "r_star": (stars.get(tic_str) or {}).get("rad", ""),
                                 "teff": (stars.get(tic_str) or {}).get("teff", "")}, ST_CANDIDATE_COLUMNS)
            st_tics.append(tic_str)
            st_views.append(st["view"])
            st_t_mid.append(st["t_mid"])
            st_sector.append(row["sector"] if row.get("sector", "") != "" else -1)
            st_uri.append(data_uri)
            print(f"[TEK GECIS] TIC {tic_str} | t={st['t_mid']:.3f} | {st['dur_h']} sa | {st['depth_ppm']:.0f} ppm | SES={st['ses']} (ters {st['ses_inv']}) {st['tag']}")
        _append_csv(scan_log, row, scan_columns)
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
        record_scan_outcome(seen_state, tic_str, row["status"], row.get("sector", item_sector), item_meta)

        # FLTI: yalnizca injection_log.csv'ye yazar; gercek tarama dosyalarina ve sayaclara dokunmaz
        if lc is not None and is_injection_target(tic_str) and "n_points" in row:
            deadline = started + MAX_RUNTIME_SEC - INJECTION_MIN_REMAINING_SEC
            try:
                inj_rows = run_injections(lc, tic_str, row, deadline=deadline)
            except Exception as e:  # olcum altyapisi gercek taramayi asla durdurmamali
                print(f"FLTI uyarisi TIC {tic_str}: {type(e).__name__}: {e}")
                inj_rows = []
            for inj_row in inj_rows:
                inj_row.update(pipeline_version=PIPELINE_VERSION, run_utc=run_utc)
                _append_csv(injection_log, inj_row, INJECTION_LOG_COLUMNS)
                n_injected += 1
            if v4:
                try:
                    st_rows = run_single_transit_injections(lc, tic_str, row, deadline=deadline, star=stars.get(tic_str), dumps=dumps)
                except Exception as e:
                    print(f"Tek gecis FLTI uyarisi TIC {tic_str}: {type(e).__name__}: {e}")
                    st_rows = []
                for inj_row in st_rows:
                    inj_row.update(pipeline_version=PIPELINE_VERSION, run_utc=run_utc)
                    _append_csv(st_injection_log, inj_row, ST_INJECTION_LOG_COLUMNS)
                    n_injected += 1
        lc = None
        gc.collect()

    if collected_tics:
        out_npz = batch_output_path(PENDING_DIR, "batch", utc_now)
        np.savez_compressed(
            out_npz,
            tic_ids=np.array(collected_tics),
            global_views=np.array(collected_g, dtype=np.float32),
            local_views=np.array(collected_l, dtype=np.float32),
            scalars=np.array(collected_scalars, dtype=np.float32),
            sde=np.array(collected_sde, dtype=np.float32),
            t0=np.array(collected_t0, dtype=np.float64),  # BTJD; float32 ~10 s cozunurluk kaybeder
            sector=np.array(collected_sector, dtype=np.int16),
            data_uri=np.array(collected_uri),
            has_spoc_dv=np.array(collected_dv, dtype=bool),
            pipeline_version=np.array(PIPELINE_VERSION),
            run_seed=np.array(run_seed, dtype=np.int64),
        )
        print(f"Kaydedildi: {out_npz} ({len(collected_tics)} aday)")

    if st_tics:
        out_npz = batch_output_path(PENDING_DIR, "st_batch", utc_now)
        np.savez_compressed(
            out_npz,
            tic_ids=np.array(st_tics),
            views=np.array(st_views, dtype=np.float32),  # +-1.5 g, 301 kutu, detrend edilmis aki
            t_mid=np.array(st_t_mid, dtype=np.float64),
            sector=np.array(st_sector, dtype=np.int16),
            data_uri=np.array(st_uri),
            pipeline_version=np.array(PIPELINE_VERSION),
            run_seed=np.array(run_seed, dtype=np.int64),
        )
        print(f"Kaydedildi: {out_npz} ({len(st_tics)} tek gecis adayi)")

    print("Durum ozeti:", ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items())))
    print(f"FLTI enjeksiyonu: {n_injected} | Yeniden deneme kuyrugu: {len(seen_state['retry_queue'])}")

    seen_state["last_seed"] = run_seed
    save_seen_state(seen_state, seen_path)
    with open(cursor_file, "w") as f_cur:
        f_cur.write(str(start_idx + n_queue_done))


if __name__ == "__main__":
    process_batch()
