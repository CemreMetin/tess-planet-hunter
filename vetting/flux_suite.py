"""B3 — Aki dogrulama (LEO-Vetter 1.2.0) ve 4 parametre belirsizlikleri; exovetter LPP bagimsiz sekil testi."""
import numpy as np
from leo_vetter.main import TCELightCurve
from leo_vetter import thresholds as leo_thr
from leo_vetter.stellar import quadratic_ldc
from vetting.multisector import refine_bls

LPP_MAX = 3.0
N_BOOT = 30
DEFAULT_REL_ERR = 0.10


def star_dict(meta):
    """LEO yildiz sozlugu; TIC basligindan. Eksik hata -> %10, kutle -> logg + R (M = g R^2)."""
    def val(key, default):
        try:
            v = float(meta.get(key))
            return v if np.isfinite(v) and v > 0 else default
        except (TypeError, ValueError):
            return default
    rad, teff, logg = val("RADIUS", 1.0), val("TEFF", 5500.0), val("LOGG", 4.44)
    mass = 10 ** (logg - 4.438) * rad**2
    u1, u2 = quadratic_ldc(teff, logg)
    return {"rad": rad, "mass": mass, "Teff": teff, "logg": logg, "rho": mass / rad**3,
            "e_rad": DEFAULT_REL_ERR * rad, "e_mass": DEFAULT_REL_ERR * mass, "e_Teff": 150.0,
            "u1": float(u1), "u2": float(u2)}


def leo_checks(metrics):
    """Her LEO testini ayri calistirir: hangi FA / FP testinin tetiklendigi dossier'de gorunsun."""
    th = leo_thr._default_thresholds
    fa = [leo_thr.weak, leo_thr.invalid_transits, leo_thr.bad_shape, leo_thr.non_unique, leo_thr.chases, leo_thr.dmm,
          leo_thr.single_event, leo_thr.bad_fit, leo_thr.sinusoidal, leo_thr.unphysical_duration, leo_thr.asymmetric,
          leo_thr.chi, leo_thr.data_gapped]
    fp = [leo_thr.odd_even, leo_thr.vshaped, leo_thr.large, leo_thr.secondary]
    out = {"FA": [], "FP": [], "errors": []}
    for case, tests in (("FA", fa), ("FP", fp)):
        for test in tests:
            try:
                flag, msg = test(metrics, th)
                if bool(flag):
                    out[case].append(f"{test.__name__}: {msg}")
            except Exception as e:  # eksik metrik (ornegin basarisiz fit)
                out["errors"].append(f"{test.__name__}: {type(e).__name__} {e}")
    return out


def _finite(x):
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def bootstrap_params(t, f, e, period, dur, n=N_BOOT, seed=0):
    """Gecis epoklarini yeniden ornekleyip dar BLS ile yeniden kestirir. Doner: (sigma_P, sigma_T0, sigma_depth, sigma_dur)."""
    rng = np.random.default_rng(seed)
    t_ref = float(np.median(t))
    epochs = np.round((t - t_ref) / period)
    uniq = np.unique(epochs)
    sols = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(epochs == k)[0] for k in pick])
        try:
            s, _ = refine_bls(t[idx], f[idx], e[idx], period, dur, aliases=(1.0,), frac=0.005)
        except Exception:
            continue
        s["t0"] += np.round((t_ref - s["t0"]) / s["period"]) * s["period"]
        sols.append((s["period"], s["t0"], s["depth"], s["duration"]))
    if len(sols) < 5:
        return (np.nan,) * 4
    return tuple(float(x) for x in np.std(np.array(sols), axis=0, ddof=1))


def run_leo(tic, t, raw, flux, err, period, t0, dur, star):
    tlc = TCELightCurve(tic, t, raw, flux, err, period, t0, dur)
    tlc.compute_flux_metrics(star, verbose=False)
    return tlc


def run_lpp(t, flux, period, t0, dur, depth_ppm, snr):
    """exovetter LPP (Thompson+ 2015 harita). Sorun cikarsa status ile doner, cokmez."""
    try:
        import astropy.units as u
        import lightkurve as lk
        from exovetter import const as exo_const
        from exovetter.tce import Tce
        from exovetter.vetters import Lpp
        tce = Tce(period=period * u.day, epoch=t0 * u.day, epoch_offset=0 * u.day,
                  duration=dur * 24 * u.hr, depth=depth_ppm * exo_const.ppm, snr=snr)
        res = Lpp().run(tce, lk.LightCurve(time=t, flux=flux))
        val = float(res["norm_lpp"])
        return {"status": "OK", "norm_lpp": val, "raw_lpp": float(res["raw_lpp"]), "pass": bool(val <= LPP_MAX)}
    except Exception as e:
        return {"status": f"FAILED: {type(e).__name__}: {str(e)[:160]}", "norm_lpp": None, "pass": None}


def flux_suite(tic, ms, period, t0, dur, meta):
    """ms: multisector.load_sectors ciktisi. Doner: dict(params, leo, lpp, star, tlc)."""
    t, raw, flux, err = ms["time"], ms["raw"], ms["flux"], ms["flux_err"]
    star = star_dict(meta or {})
    out = {"star": star}
    try:
        tlc = run_leo(tic, t, raw, flux, err, period, t0, dur, star)
        m = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in tlc.metrics.items()}
        out.update(leo_status="OK", leo_metrics=m, leo=leo_checks(m), tlc=tlc)
    except Exception as e:
        m = {}
        out.update(leo_status=f"FAILED: {type(e).__name__}: {str(e)[:160]}", leo_metrics={}, leo={"FA": [], "FP": [], "errors": []}, tlc=None)

    # LEO transit fiti dogrudan; derinlik LEO kutu derinligi + pembe gurultu hatasi (Pont+ 2006)
    params = {
        "period": (m.get("transit_per", np.nan), m.get("transit_per_err", np.nan)),
        "t0": (m.get("transit_epo", np.nan), m.get("transit_epo_err", np.nan)),
        "depth_ppm": (m.get("dep", np.nan) * 1e6, m.get("err", np.nan) * 1e6),
        "dur_h": (m.get("transit_dur", np.nan) * 24, m.get("transit_dur_err", np.nan) * 24),
    }
    source = {k: "leo" for k in params}
    missing = [k for k, (v, s) in params.items() if not (_finite(v) and _finite(s) and s > 0)]
    if missing:
        boot = dict(zip(("period", "t0", "depth_ppm", "dur_h"), bootstrap_params(t, flux, err, period, dur)))
        boot["depth_ppm"] *= 1e6
        boot["dur_h"] *= 24
        fallback = {"period": period, "t0": t0, "depth_ppm": np.nan, "dur_h": dur * 24}
        for k in missing:
            v, s = params[k]
            params[k] = (v if _finite(v) else fallback[k], boot[k])
            source[k] = "bootstrap"
    out["params"] = {k: {"value": float(v), "sigma": float(s), "source": source[k]} for k, (v, s) in params.items()}

    snr = m.get("MES", np.nan)
    out["lpp"] = run_lpp(t, flux, period, t0, dur, params["depth_ppm"][0], snr if _finite(snr) else 10.0)
    return out
