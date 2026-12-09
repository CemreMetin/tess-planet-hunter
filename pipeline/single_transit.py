"""Track B: tek gecis (P > ~13 g) dedektoru. Saf NumPy, O(N log N) kayan kutu.

Girdi flare maskeli, QUALITY-hard isik egrisidir; ters aki (-flux) kalibrasyonu ayni girdide calisir,
bu yuzden flare maskesi ONCE uygulanmalidir (yoksa flare'ler -flux'ta sahte dip olur).
SES = kutu derinligi / (1.4826 MAD(kutu derinligi serisi)): o zaman olceginin kirmizi gurultusunu icerir.
"""
import numpy as np
from wotan import flatten as wotan_flatten
from lightkurve.utils import TessQualityFlags
from pipeline.injection import a_over_rstar

DUR_GRID_H = np.array([1.5, 2.5, 4.0, 6.0, 8.0, 10.0])
P_CEIL_DAYS = 730.0  # T_max: bu periyotta b=0 dairesel gecis suresi
T_MAX_MARGIN = 1.2  # (1 + Rp/R*) ve hafif eksantriklik payi
# 125 S85/86 M/K cucesi (AltaiPony maskeli): ses_inv medyan 4.4, p90 7.9, p95 10.2; 8.0'da veto sonrasi 0 yanlis aday
SES_MIN = 8.0
DEPTH_MIN_PPM = 500.0
MAX_RP_EARTH = 22.0
OOT_INNER, OOT_OUTER = 0.75, 4.0  # yerel taban halkasi, sure katlari
MIN_IN, MIN_OOT = 8, 30
EDGE_DAYS = 0.5
GAP_DAYS = 0.15  # S85/86 7 g yorunge downlink bosluklari ~0.21 g; 0.3 g bunlari kaciriyordu
HOLE_DAYS = 0.05
SPIKE_DROP = 2
SYM_Z_MAX = 3.0
STEP_Z_MAX = 3.0
SAP_RATIO_MIN = 0.5
BKG_Z_MAX = 4.0  # TIC 77355986 sacilan isik 4.8, TOI-1899 b 0.8-1.1; ~45 noktada beyaz gurultu asimi ~%0.3
UNIQUE_MASK = 2.5  # sure katlari
MULTI_RATIO, MULTI_SES = 0.7, 7.0
NOISY_RATIO, NOISY_N = 0.65, 4
DUMP_PAD_DAYS = 1.0 / 24  # kutu dump'i bu payla ortmesin; dump artefakti yereldir (S67'de 11 dump: genis pencere veriyi yer)


def max_duration_h(r_star, logg=None):
    """b=0, P=P_CEIL dairesel yorungede gecis suresi (saat) x pay. Daha uzun "gecis" bu yildiz icin fiziksel degil."""
    a_rs = a_over_rstar(P_CEIL_DAYS, r_star, logg)
    return T_MAX_MARGIN * 24.0 * P_CEIL_DAYS / (np.pi * a_rs)


def duration_grid(r_star, logg=None):
    grid = DUR_GRID_H[DUR_GRID_H <= max_duration_h(r_star, logg)]
    return grid if len(grid) else DUR_GRID_H[:1]


def detrend(t, f, max_dur_days):
    """Genis biweight (Hippke 2019: pencere ~3 x en uzun sure). Asagi yonde kirpma yok."""
    window = max(1.0, 3.0 * max_dur_days)
    flat = wotan_flatten(t, f, method="biweight", window_length=window, break_tolerance=0.5, edge_cutoff=0.0, cval=5.0)
    return flat


def dump_times(time, quality):
    """Momentum bosaltma (Desat) kadanslarinin zamanlari: maskesiz QUALITY dizisinden."""
    return np.asarray(time)[(np.asarray(quality).astype(int) & TessQualityFlags.Desat) > 0]


def _window_sums(t, cs, lo_off, hi_off):
    lo = np.searchsorted(t, t + lo_off, side="left")
    hi = np.searchsorted(t, t + hi_off, side="right")
    return cs[hi] - cs[lo], hi - lo


def box_series(t, f, dur):
    """Her kadans merkezli kutu: derinlik = yerel halka ortalamasi - kutu ortalamasi. Doner: depth, n_in, valid."""
    cs = np.concatenate([[0.0], np.cumsum(f)])
    s_in, n_in = _window_sums(t, cs, -0.5 * dur, 0.5 * dur)
    s_l, n_l = _window_sums(t, cs, -OOT_OUTER * dur, -OOT_INNER * dur)
    s_r, n_r = _window_sums(t, cs, OOT_INNER * dur, OOT_OUTER * dur)
    cadence = float(np.median(np.diff(t)))
    need = max(MIN_IN, int(0.6 * dur / cadence))
    n_oot = n_l + n_r
    valid = (n_in >= need) & (n_oot >= MIN_OOT)
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = (s_l + s_r) / n_oot - s_in / n_in
    return np.where(valid, depth, np.nan), n_in, valid


def _scan(t, f, durs_days, edge_dist, dumps):
    """Her sure icin SES serisi. Kenar / dump pencereleri argmax'tan ONCE dislanir: artefakt en iyi tepeyi kapmasin.

    Doner: liste (dur, depth, ses, sigma). sigma tum gecerli merkezlerden (dislananlar dahil) olculur.
    """
    out = []
    for dur in durs_days:
        depth, _, valid = box_series(t, f, dur)
        d = depth[valid]
        if d.size < 50:
            continue
        sigma = 1.4826 * float(np.median(np.abs(d - np.median(d))))
        if sigma > 0:
            allowed = edge_dist >= EDGE_DAYS
            if dumps is not None and len(dumps):
                dd = np.sort(np.asarray(dumps, dtype=np.float64))
                j = np.clip(np.searchsorted(dd, t), 1, len(dd))
                near = np.minimum(np.abs(t - dd[j - 1]), np.abs(t - dd[np.minimum(j, len(dd) - 1)]))
                allowed &= near >= 0.5 * dur + DUMP_PAD_DAYS
            out.append((dur, depth, np.where(allowed, depth / sigma, np.nan), sigma))
    return out


def _peaks(t, ses, dur, n_max=NOISY_N + 1):
    """Birbirinden UNIQUE_MASK x sure uzak en guclu n_max tepe (ses degerleri, zamanlari)."""
    s = np.where(np.isfinite(ses), ses, -np.inf).copy()
    vals, times = [], []
    for _ in range(n_max):
        i = int(np.argmax(s))
        if not np.isfinite(s[i]):
            break
        vals.append(float(s[i]))
        times.append(float(t[i]))
        s[np.abs(t - t[i]) < UNIQUE_MASK * dur] = -np.inf
    return vals, times


def _segment_edges(t):
    gaps = np.where(np.diff(t) > GAP_DAYS)[0]
    return np.concatenate([[t[0]], t[gaps], t[gaps + 1], [t[-1]]])


def search(t, f, r_star=1.0, logg=None, sap=None, bkg=None, dumps=None):
    """t, f: flare maskeli, duzlestirilmis (~1) aki. sap: ayni sekilde duzlestirilmis SAP; bkg: SAP_BKG.

    Doner: dict (status: st_candidate | st_<veto> | st_none, olculer, tag).
    """
    t = np.asarray(t, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    sap = None if sap is None else np.asarray(sap, dtype=np.float64)[ok]
    bkg = None if bkg is None else np.asarray(bkg, dtype=np.float64)[ok]
    durs = duration_grid(r_star, logg) / 24.0
    res = {"status": "st_none", "t_mid": np.nan, "dur_h": np.nan, "depth_ppm": np.nan, "ses": np.nan, "ses_inv": np.nan,
           "ses_2nd": np.nan, "n_strong": 0, "rp_rearth": np.nan, "ses_drop2": np.nan, "sym_z": np.nan, "step_z": np.nan,
           "sap_ratio": np.nan, "bkg_z": np.nan, "dur_max_h": round(float(durs[-1] * 24), 2), "tag": ""}
    if t.size < 200:
        return {**res, "status": "st_too_few_points"}

    edges = _segment_edges(t)
    edge_dist = np.min(np.abs(t[:, None] - edges[None, :]), axis=1)
    scans = _scan(t, f, durs, edge_dist, dumps)
    inv = _scan(t, 2.0 - f, durs, edge_dist, dumps)  # ters aki: ayni filtre ve maske, yukari olaylar
    if not scans or all(np.isnan(s).all() for _, _, s, _ in scans):
        return res
    res["ses_inv"] = round(max(float(np.nanmax(s)) for _, _, s, _ in inv if not np.isnan(s).all()), 2) if inv else np.nan
    dur, depth, ses, sigma = max((x for x in scans if not np.isnan(x[2]).all()), key=lambda x: np.nanmax(x[2]))
    i = int(np.nanargmax(ses))
    tm, d = float(t[i]), float(depth[i])
    vals, _ = _peaks(t, ses, dur)
    res.update(t_mid=round(tm, 5), dur_h=round(dur * 24, 2), depth_ppm=round(d * 1e6, 1), ses=round(vals[0], 2),
               ses_2nd=round(vals[1], 2) if len(vals) > 1 else np.nan, n_strong=int(sum(v >= NOISY_RATIO * vals[0] for v in vals)),
               rp_rearth=round(float(np.sqrt(max(d, 0.0)) * r_star * 109.1), 2))

    def veto(name):
        return {**res, "status": f"st_{name}"}

    if vals[0] < SES_MIN:
        return veto("ses_low")
    if np.isfinite(res["ses_inv"]) and vals[0] < res["ses_inv"]:
        return veto("inverted")  # yildizin en guclu yukari olayi dipten guclu: gurultu
    if d * 1e6 < DEPTH_MIN_PPM:
        return veto("shallow")
    if res["rp_rearth"] > MAX_RP_EARTH:
        return veto("too_big")

    inn = np.abs(t - tm) < 0.5 * dur
    if np.max(np.diff(t[inn])) > HOLE_DAYS:
        return veto("hole")

    oot_l = (t - tm > -OOT_OUTER * dur) & (t - tm < -OOT_INNER * dur)
    oot_r = (t - tm > OOT_INNER * dur) & (t - tm < OOT_OUTER * dur)
    base = float(np.mean(f[oot_l | oot_r]))
    kept = np.sort(f[inn])[SPIKE_DROP:]
    res["ses_drop2"] = round((base - float(np.mean(kept))) / sigma, 2)
    if res["ses_drop2"] < SES_MIN:
        return veto("spike")
    # Yari kutu ~ sigma*sqrt(2) gurultulu: fark hatasi 2 sigma (kirmizi gurultuyu kutu serisinden devralir)
    d_l = base - float(np.mean(f[inn & (t < tm)]))
    d_r = base - float(np.mean(f[inn & (t >= tm)]))
    res["sym_z"] = round(abs(d_l - d_r) / (2.0 * sigma), 2)
    if res["sym_z"] > SYM_Z_MAX:
        return veto("asymmetric")
    res["step_z"] = round(abs(float(np.mean(f[oot_l])) - float(np.mean(f[oot_r]))) / (np.sqrt(2.0) * sigma), 2)
    if res["step_z"] > STEP_Z_MAX:
        return veto("step")

    if sap is not None and np.isfinite(sap[inn]).any():
        sap_d = float(np.nanmean(sap[oot_l | oot_r]) - np.nanmean(sap[inn]))
        res["sap_ratio"] = round(sap_d / d, 2)
        if res["sap_ratio"] < SAP_RATIO_MIN:
            return veto("sap_missing")
    ring = (oot_l | oot_r) & np.isfinite(bkg) if bkg is not None else None
    if ring is not None and ring.sum() >= MIN_OOT and (inn & np.isfinite(bkg)).any():
        # Yerel 2. derece trend cikar (sacilan isik egimi sulandirmasin); kutudaki en buyuk |artik| / halka sigmasi.
        # Ortalama/sqrt(n) degil: arka plan artiklari korelasyonlu, gercek gezegende (TOI-1899) de 3.5-5.6 veriyordu.
        coef = np.polyfit(t[ring] - tm, bkg[ring], 2)
        r_ring = bkg[ring] - np.polyval(coef, t[ring] - tm)
        b_sig = 1.4826 * float(np.median(np.abs(r_ring - np.median(r_ring))))
        r_in = bkg[inn & np.isfinite(bkg)] - np.polyval(coef, t[inn & np.isfinite(bkg)] - tm)
        if b_sig > 0:
            res["bkg_z"] = round(float(np.max(np.abs(r_in))) / b_sig, 2)
            if res["bkg_z"] > BKG_Z_MAX:
                return veto("background")

    if res["n_strong"] >= NOISY_N:
        return veto("noisy_star")
    if len(vals) > 1 and vals[1] >= MULTI_RATIO * vals[0] and vals[1] >= MULTI_SES:
        res["tag"] = "multi_dip"
    return {**res, "status": "st_candidate"}
