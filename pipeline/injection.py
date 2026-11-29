"""FLTI (Flux-Level Transit Injection): pipeline tamligini gercek isik egrilerinde olcer.

Secilen yildizin ham (detrending oncesi) isik egrisine batman modeli carpilir ve ayni
analyze_lightcurve'den gecirilir. Sonuc yalnizca data/injection_log.csv'ye gider.
"""
import time
import numpy as np
import batman

INJECTION_EVERY = 20  # int(tic) % 20 == 0 -> ~%5 yildiz
N_INJECTIONS = 4
INJECTION_MIN_REMAINING_SEC = 5 * 60  # Gercek taramaya en az bu kadar sure birak
SDE_DETECT = 7.0
P_RANGE = (0.5, 11.0)
RP_RS_RANGE = (0.01, 0.20)
CADENCE_MIN = 2.0
PERIOD_TOL = 0.01
HARMONICS = (2.0, 0.5, 3.0, 1.0 / 3.0)

INJECTION_LOG_COLUMNS = [
    "tic_id", "inj_id", "sector", "tmag", "r_star", "teff", "noise_ppm",
    "p_inj", "t0_inj", "rp_rs_inj", "b_inj", "a_rs_inj", "dur_inj_h", "depth_inj_ppm", "n_tr_inj",
    "expected_snr", "supersample", "sde", "p_rec", "t0_rec", "depth_rec_ppm",
    "detected_bls", "recovered_harmonic", "passed_vetos", "veto_status", "veto_reason",
    "pipeline_version", "run_utc",
]


def is_injection_target(tic_str):
    try:
        return int(tic_str) % INJECTION_EVERY == 0
    except ValueError:
        return False


def limb_darkening(teff):
    # Yaklasik TESS bandi kuadratik katsayilari (Claret 2017, logg~4.5, [M/H]=0), 3 Teff bandi.
    # Tamlik olcumu LDC'ye zayif duyarli; BLS zaten kutu arar.
    if teff < 4500:
        return [0.35, 0.30]
    if teff < 6000:
        return [0.40, 0.22]
    return [0.30, 0.25]


def a_over_rstar(period, r_star, logg):
    """Kepler 3: a/R* = 4.206 P^(2/3) rho^(1/3) (P gun, rho gunes birimi). logg yoksa M ~ R varsayilir."""
    if logg is not None and np.isfinite(logg):
        rho = 10.0 ** (logg - 4.438) / r_star
    else:
        rho = 1.0 / r_star**2
    return 4.206 * period ** (2.0 / 3.0) * rho ** (1.0 / 3.0)


def transit_durations(period, a_rs, k, b):
    """Doner: (T14, T12) gun. Sirayan (grazing) geciste T23 = 0, T12 = T14 / 2."""
    sin_i = np.sqrt(max(1.0 - (b / a_rs) ** 2, 1e-12))
    t14 = period / np.pi * np.arcsin(min(np.sqrt(max((1 + k) ** 2 - b**2, 0.0)) / (a_rs * sin_i), 1.0))
    inner = (1 - k) ** 2 - b**2
    t23 = period / np.pi * np.arcsin(min(np.sqrt(inner) / (a_rs * sin_i), 1.0)) if inner > 0 else 0.0
    return t14, 0.5 * (t14 - t23) if t23 > 0 else 0.5 * t14


def supersample_factor(t12_days):
    # Kipping (2010): giris suresi kadansin ~5 katindan kisaysa kadans icinde ortalama al
    t12_min = t12_days * 1440.0
    return 5 if CADENCE_MIN / max(t12_min, 0.1) > 0.20 else 1


def count_transits(time, period, t0, t14):
    epochs = np.round((time - t0) / period)
    in_tr = np.abs(time - (t0 + epochs * period)) < 0.5 * t14
    return int(len(np.unique(epochs[in_tr]))), int(np.sum(in_tr))


def draw_params(rng, time, r_star, logg, max_tries=50):
    """Log-duzgun P ve Rp/R*, duzgun b ve t0; en az 2 gecisi veride olan ilk cekilis."""
    t_start = float(time.min())
    for _ in range(max_tries):
        period = float(np.exp(rng.uniform(*np.log(P_RANGE))))
        k = float(np.exp(rng.uniform(*np.log(RP_RS_RANGE))))
        b = float(rng.uniform(0.0, 1.0))
        t0 = float(t_start + rng.uniform(0.0, period))
        a_rs = a_over_rstar(period, r_star, logg)
        if a_rs <= 1.0 + k:
            continue
        t14, t12 = transit_durations(period, a_rs, k, b)
        n_tr, n_in = count_transits(time, period, t0, t14)
        if t14 > 0 and n_tr >= 2:
            return dict(period=period, t0=t0, k=k, b=b, a_rs=a_rs, t14=t14, t12=t12, n_tr=n_tr, n_in=n_in)
    return None


def transit_model(time, params, u):
    """Carpimsal Mandel-Agol modeli; yalnizca |faz| < 1.5 x T14 icinde hesaplanir (gerisi 1)."""
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = params["t0"], params["period"], params["k"], params["a_rs"]
    p.inc = float(np.degrees(np.arccos(params["b"] / params["a_rs"])))
    p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, list(u), "quadratic"

    model = np.ones_like(time)
    epochs = np.round((time - params["t0"]) / params["period"])
    near = np.abs(time - (params["t0"] + epochs * params["period"])) < 1.5 * params["t14"]
    if np.any(near):
        ss = supersample_factor(params["t12"])
        m = batman.TransitModel(p, time[near], supersample_factor=ss, exp_time=CADENCE_MIN / 1440.0)
        model[near] = m.light_curve(p)
    return model


def inject(lc, params, u):
    """Ham isik egrisinin kopyasina modeli carpar (flux_err ayni oranda olceklenir)."""
    model = transit_model(np.asarray(lc.time.value, dtype=np.float64), params, u)
    out = lc.copy()
    out.flux = out.flux * model
    out.flux_err = out.flux_err * model
    return out


def _wrapped_dt(t0_rec, t0_inj, period):
    return abs(((t0_rec - t0_inj + 0.5 * period) % period) - 0.5 * period)


def match_ephemeris(p_rec, t0_rec, p_inj, t0_inj, dur_inj):
    """Doner: (fundamental, harmonic). Periyot %1 icinde + faz sarimli epok farki."""
    if not (np.isfinite(p_rec) and np.isfinite(t0_rec)):
        return False, False
    tol = min(0.5 * dur_inj, 0.05 * p_inj)
    fundamental = abs(p_rec / p_inj - 1.0) < PERIOD_TOL and _wrapped_dt(t0_rec, t0_inj, p_inj) < tol
    harmonic = False
    for h in HARMONICS:
        if abs(p_rec / (h * p_inj) - 1.0) < PERIOD_TOL:
            # Her iki epok dizisinin ortak alt kumesi kisa periyotta hizali olmali
            harmonic = _wrapped_dt(t0_rec, t0_inj, min(p_rec, p_inj)) < tol
            break
    return bool(fundamental), bool(harmonic and not fundamental)


def run_injections(lc, tic_str, base_row, deadline, n=N_INJECTIONS):
    """Bellekteki ham egriye n bagimsiz enjeksiyon. Doner: injection_log satirlari (dosyaya yazmaz).

    deadline: time.monotonic() degeri; asilirsa kalan enjeksiyonlar atlanir.
    """
    from pipeline.worker import analyze_lightcurve  # dongusel import: worker bu modulu yukler

    meta = getattr(lc, "meta", {}) or {}
    r_star = _finite(meta.get("RADIUS"), 1.0)
    teff = _finite(meta.get("TEFF"), 5500.0)
    logg = _finite(meta.get("LOGG"), np.nan)
    u = limb_darkening(teff)
    time_arr = np.asarray(lc.time.value, dtype=np.float64)
    noise = _finite(base_row.get("noise_ppm"), np.nan)

    rows = []
    for i in range(n):
        if time.monotonic() > deadline:
            break
        rng = np.random.default_rng([int(tic_str), i])  # tekrarlanabilir
        params = draw_params(rng, time_arr, r_star, logg)
        if params is None:
            continue
        depth_ppm = params["k"] ** 2 * 1e6
        res = analyze_lightcurve(inject(lc, params, u), tic_str, flares_csv=None)
        p_rec, t0_rec, sde = (_finite(res.get(c), np.nan) for c in ("period", "t0", "sde"))
        fundamental, harmonic = match_ephemeris(p_rec, t0_rec, params["period"], params["t0"], params["t14"])
        detected = bool(fundamental and sde >= SDE_DETECT)
        rows.append({
            "tic_id": tic_str, "inj_id": i, "sector": base_row.get("sector", ""),
            "tmag": _finite(meta.get("TESSMAG"), np.nan), "r_star": r_star, "teff": teff, "noise_ppm": noise,
            "p_inj": round(params["period"], 6), "t0_inj": round(params["t0"], 6), "rp_rs_inj": round(params["k"], 5),
            "b_inj": round(params["b"], 4), "a_rs_inj": round(params["a_rs"], 3), "dur_inj_h": round(params["t14"] * 24, 3),
            "depth_inj_ppm": round(depth_ppm, 1), "n_tr_inj": params["n_tr"],
            "expected_snr": round(depth_ppm / noise * np.sqrt(params["n_in"]), 2) if noise > 0 else np.nan,
            "supersample": supersample_factor(params["t12"]),
            "sde": sde, "p_rec": p_rec, "t0_rec": t0_rec,
            "depth_rec_ppm": res.get("depth_ppm", np.nan),
            "detected_bls": detected,
            "recovered_harmonic": bool(harmonic and sde >= SDE_DETECT),
            "passed_vetos": bool(detected and res.get("status") == "candidate"),
            "veto_status": res.get("status", ""), "veto_reason": res.get("reason", ""),
        })
    return rows


def _finite(val, default):
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default
