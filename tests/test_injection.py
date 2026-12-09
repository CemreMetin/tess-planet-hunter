"""Sentetik enjeksiyon testi (ag gerektirmez): python -m tests.test_injection"""
import os
import tempfile
import time
import numpy as np
import lightkurve as lk
from wotan import flatten as wotan_flatten
from pipeline.worker import analyze_lightcurve
from pipeline.vetos import run_analytical_vetos, dmm_check
from pipeline.injection import (
    INJECTION_LOG_COLUMNS, is_injection_target, limb_darkening, match_ephemeris, run_injections,
    supersample_factor, transit_durations, transit_model,
)


def _synthetic_lc(seed, variability_amp=0.003, variability_period=3.7, transit=None):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, 27.0, 2.0 / 1440.0) + 2000.0
    f = 1.0 + variability_amp * np.sin(2 * np.pi * t / variability_period) + rng.normal(0, 1e-3, t.size)
    if transit:
        period, t0, dur, depth = transit
        in_tr = np.abs(((t - t0 + 0.5 * period) % period) - 0.5 * period) < dur / 2
        f[in_tr] -= depth
    return lk.LightCurve(time=t, flux=f, flux_err=np.full(t.size, 1e-3))


def test_recovers_injected_hot_jupiter_depth():
    row = analyze_lightcurve(_synthetic_lc(1, transit=(2.5, 2001.3, 0.12, 0.015)), "inj")
    assert row["status"] == "candidate", row
    assert abs(row["period"] - 2.5) / 2.5 < 2e-3, row
    # Maskeli detrending ile derinlik %10 icinde kalmali (tek gecisli surumde %30-60 eziliyordu)
    assert abs(row["depth_ppm"] - 15000) / 15000 < 0.10, row


def test_rejects_pure_noise_and_fast_variability():
    for seed in range(3):
        row = analyze_lightcurve(_synthetic_lc(10 + seed, variability_amp=0.005, variability_period=0.55), "noise")
        assert row["status"] != "candidate", row


def test_fast_pulsator_is_vetoed():
    # TX Ret benzeri: 2.5 saatlik dalga; BLS 5x harmonigi katlar
    for seed in range(3):
        row = analyze_lightcurve(_synthetic_lc(20 + seed, variability_amp=0.004, variability_period=0.104), "puls")
        assert row["status"] != "candidate", row


def test_match_ephemeris():
    assert match_ephemeris(2.501, 2001.30, 2.5, 2001.31, 0.12) == (True, False)
    assert match_ephemeris(5.0, 2001.30, 2.5, 2001.30, 0.12) == (False, True)
    assert match_ephemeris(1.25, 2002.55, 2.5, 2001.30, 0.12) == (False, True)  # yarim periyot, ara epok
    assert match_ephemeris(2.5, 2001.90, 2.5, 2001.30, 0.12) == (False, False)  # dogru P, yanlis epok
    assert match_ephemeris(3.1, 2001.30, 2.5, 2001.30, 0.12) == (False, False)
    assert match_ephemeris(2.5, 2003.80, 2.5, 2001.30, 0.12) == (True, False)  # bir tur sonraki epok


def test_supersample_factor():
    assert supersample_factor(5.0 / 1440) == 5  # 5 dk giris < 10 dk
    assert supersample_factor(30.0 / 1440) == 1


def test_injection_model_depth():
    lc = _synthetic_lc(3, variability_amp=0.0)
    params = dict(period=3.0, t0=2001.0, k=0.1, b=0.2, a_rs=9.0)
    params["t14"], params["t12"] = transit_durations(3.0, 9.0, 0.1, 0.2)
    model = transit_model(np.asarray(lc.time.value), params, limb_darkening(5500))
    assert 0.009 < 1.0 - model.min() < 0.014, model.min()  # k^2 = 0.01, uzuv kararmasi derinlestirir
    assert np.all(model[np.abs(lc.time.value - 2002.5) < 0.2] == 1.0)


def test_flti_recovers_and_is_isolated():
    lc = _synthetic_lc(5, variability_amp=0.002)
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            base = analyze_lightcurve(lc, "100", flares_csv=None)
            rows = run_injections(lc, "100", base, deadline=time.monotonic() + 600, n=4)
            assert os.listdir(tmp) == [], os.listdir(tmp)  # hicbir log/batch dosyasi yazilmadi
        finally:
            os.chdir(cwd)
    assert len(rows) == 4 and all(set(INJECTION_LOG_COLUMNS) - {"pipeline_version", "run_utc"} <= set(r) for r in rows)
    for r in rows:
        assert not r["passed_vetos"] or r["detected_bls"], r
        # 1 ppt gurultude SNR >> 20 ise BLS bulmali
        if r["expected_snr"] > 40 and r["dur_inj_h"] > 1.0:
            assert r["detected_bls"] or r["recovered_harmonic"], r
    assert is_injection_target("1000") and not is_injection_target("1001")


def test_injection_respects_deadline():
    assert run_injections(_synthetic_lc(6), "100", {}, deadline=time.monotonic() - 1) == []


def _flat_arrays(seed, period, t0, dur, depth, noise=1e-3, span=(2000.0, 2027.0), gaps=()):
    """Duzlestirilmis (vetolara giden) akis: beyaz gurultu + kutu gecis, istege bagli veri bosluklari."""
    rng = np.random.default_rng(seed)
    t = np.arange(span[0], span[1], 2.0 / 1440.0)
    for a, b in gaps:
        t = t[(t < a) | (t > b)]
    f = 1.0 + rng.normal(0, noise, t.size)
    f[np.abs(((t - t0 + 0.5 * period) % period) - 0.5 * period) < dur / 2] -= depth
    return t, f


def test_wotan_biweight_mask_protects_long_transit():
    # Sig (2 sigma) gecis: biweight derin gecisi zaten aykiri sayip dislar, maske farki sig sinyalde gorunur
    t, f = _flat_arrays(7, 4.0, 2001.3, 5.0 / 24, 0.002, noise=1e-3)
    in_tr = np.abs(((t - 2001.3 + 2.0) % 4.0) - 2.0) < 2.0 / 24
    mask = np.abs(((t - 2001.3 + 2.0) % 4.0) - 2.0) < 1.5 * 5.0 / 24  # worker ile ayni: 3 x sure
    kw = dict(method="biweight", window_length=0.8, break_tolerance=0.5, edge_cutoff=0.25, cval=5.0, return_trend=True)
    _, trend_free = wotan_flatten(t, f, **kw)
    _, trend_masked = wotan_flatten(t, f, mask=mask, **kw)
    ok = in_tr & np.isfinite(trend_free) & np.isfinite(trend_masked)
    assert 1.0 - np.median(trend_free[ok]) > 0.15 * 0.002  # maskesiz: trend gecise coker (~%20 derinlik kaybi)
    assert abs(1.0 - np.median(trend_masked[ok])) < 0.05 * 0.002  # maskeli: taban korunur


def test_long_transit_depth_accuracy():
    # 5 saatlik gecis: v2 savgol (16.7 s pencere) burada long_transit_mask veriyordu
    row = analyze_lightcurve(_synthetic_lc(8, transit=(4.0, 2001.3, 5.0 / 24, 0.005)), "long")
    assert row["status"] == "candidate", row
    assert abs(row["depth_ppm"] - 5000) / 5000 < 0.10, row
    assert "long_transit_mask" not in row["reason"], row


def test_veto_gap():
    period, t0, dur = 3.0, 2001.0, 0.1
    tcs = t0 + period * np.arange(9)
    gaps = [(tc + 0.08, tc + 0.6) for tc in tcs]  # her gecisin hemen ardinda >= 0.3 g bosluk
    t, f = _flat_arrays(30, period, t0, dur, 0.005, gaps=gaps)
    passed, reason, m = run_analytical_vetos(t, f, period, t0, dur, 1.0)
    assert not passed and m["veto"] == "gap", (reason, m)


def test_dmm_catches_single_event_and_spares_shallow_planet():
    rng = np.random.default_rng(0)
    errs = np.full(8, 1.2e-4)
    single = rng.normal(0, 1.2e-4, 8)
    single[3] = 0.01
    assert dmm_check(single, errs)[0]
    # TIC 260003140 inj 2 benzeri: 256 ppm, 34 gecis, gecis basina SNR ~2.2 -> max/medyan dogal olarak > 1.5
    err = 256e-6 / 2.2
    vetoed = sum(dmm_check(256e-6 + rng.normal(0, err, 34), np.full(34, err))[0] for _ in range(500))
    assert vetoed == 0, vetoed


def test_dmm_end_to_end_single_event():
    period, t0, dur = 2.0, 2001.0, 0.1
    t, f = _flat_arrays(31, period, t0, dur, 0.0, noise=5e-4)
    f[np.abs(t - (t0 + 5 * period)) < dur / 2] -= 0.01  # gercek gecis yok, tek derin sistematik dip
    passed, reason, m = run_analytical_vetos(t, f, period, t0, dur, 1.0)
    assert not passed and m["veto"] == "dmm", (reason, m)
    # Sig gercek gecis dizisi (gecis basina SNR ~3.4): elenmemeli
    t, f = _flat_arrays(31, period, t0, dur, 2e-4, noise=5e-4)
    passed, reason, m = run_analytical_vetos(t, f, period, t0, dur, 1.0)
    assert passed, (reason, m)


def test_veto_shp():
    period, t0, dur = 2.5, 2001.0, 0.1
    t, f = _flat_arrays(32, period, t0, dur, 0.003)
    f[np.abs(((t - t0 - 0.25 * period + 0.5 * period) % period) - 0.5 * period) < dur / 2] += 0.006  # ters "gecis"
    passed, reason, m = run_analytical_vetos(t, f, period, t0, dur, 1.0)
    assert not passed and m["veto"] == "shp", (reason, m)


def test_same_parity_two_transits_skips_odd_even():
    # Epok 0 ve 2 veride, epok 1 bosluga dusuyor: iki gecis de cift parite
    t, f = _flat_arrays(33, 5.0, 2001.0, 0.12, 0.005, span=(2000.0, 2014.0), gaps=[(2003.0, 2010.0)])
    passed, reason, m = run_analytical_vetos(t, f, 5.0, 2001.0, 0.12, 1.0)
    assert passed, (reason, m)
    assert "two_transits" in m["fa_note"] and "odd_even_skipped" in m["fa_note"], m
    passed, reason, m = run_analytical_vetos(*_flat_arrays(34, 5.0, 2001.0, 0.12, 0.005, span=(2000.0, 2004.0)), 5.0, 2001.0, 0.12, 1.0)
    assert not passed and "Yetersiz gecis sayisi" in reason, reason



def _ffi_lc(seed=3, transit=None):
    """200 s TESS-SPOC benzeri egri: QUALITY, SAP_FLUX, SAP_BKG sutunlari ve S85 basligi."""
    import astropy.units as u
    rng = np.random.default_rng(seed)
    t = np.arange(3000.0, 3027.0, 200.0 / 86400.0)
    t = t[(t < 3013.0) | (t > 3014.0)]
    f = 1.0 + 0.002 * np.sin(2 * np.pi * t / 4.3) + rng.normal(0, 1e-3, t.size)
    if transit:
        f[np.abs(t - transit[0]) < 0.5 * transit[1] / 24] -= transit[2]
    lc = lk.LightCurve(time=t, flux=f * 5000, flux_err=np.full(t.size, 5.0))
    lc["sap_flux"] = f * 4500 * u.electron / u.s
    lc["sap_bkg"] = (100.0 + rng.normal(0, 1, t.size)) * u.electron / u.s
    q = np.zeros(t.size, dtype=int)
    q[np.searchsorted(t, 3020.0)] = 32  # tek momentum dump
    lc["quality"] = q * u.dimensionless_unscaled
    lc.meta.update(SECTOR=85, RADIUS=0.5, TEFF=3700.0, LOGG=4.8, TESSMAG=11.0)
    return lc


def test_cadence_minutes_from_data():
    from pipeline.injection import cadence_minutes
    assert abs(cadence_minutes(np.arange(0, 1, 200 / 86400)) - 200 / 60) < 1e-6
    assert supersample_factor(5 / 1440, cadence_minutes(np.arange(0, 1, 1800 / 86400))) == 5


def test_track_b_inside_analyze():
    row = analyze_lightcurve(_ffi_lc(transit=(3006.3, 4.0, 3000e-6)), "177", single_transit_search=True,
                             star={"rad": 0.5, "teff": 3700.0, "logg": 4.8}, dumps=np.array([3020.0]))
    st = row["st"]
    assert st["status"] == "st_candidate" and abs(st["t_mid"] - 3006.3) < 0.05 and st["view"].shape == (301,), st
    assert np.isfinite(st["sap_ratio"]) and np.isfinite(st["bkg_z"]), st


def test_inject_scales_sap_flux():
    from pipeline.injection import inject
    lc = _ffi_lc()
    params = {"period": 50.0, "t0": 3005.0, "k": 0.08, "a_rs": 80.0, "b": 0.2,
              "t14": 4 / 24, "t12": 0.3 / 24}
    out = inject(lc, params, limb_darkening(3700.0))
    ratio = np.asarray(out["sap_flux"].value) / np.asarray(lc["sap_flux"].value)
    flux_ratio = np.asarray(out.flux.value) / np.asarray(lc.flux.value)
    assert ratio.min() < 0.995 and np.allclose(ratio, flux_ratio)

def test_single_transit_flti_rows():
    from pipeline.injection import run_single_transit_injections, ST_INJECTION_LOG_COLUMNS
    lc = _ffi_lc()
    rows = run_single_transit_injections(lc, "200", {"sector": 85, "noise_ppm": 1000}, deadline=time.monotonic() + 600,
                                         star={"rad": 0.5, "teff": 3700.0, "logg": 4.8})
    assert len(rows) == 2 and all(set(r) <= set(ST_INJECTION_LOG_COLUMNS) for r in rows), rows
    assert all(r["coverage"] >= 0.5 and 1.5 <= r["dur_inj_h"] <= 10 for r in rows), rows
    again = run_single_transit_injections(lc, "200", {}, deadline=time.monotonic() + 600, star={"rad": 0.5, "teff": 3700.0, "logg": 4.8})
    assert [r["t0_inj"] for r in rows] == [r["t0_inj"] for r in again]  # tekrarlanabilir
    assert run_single_transit_injections(lc, "200", {}, deadline=time.monotonic() - 1) == []


def test_process_batch_v4_outputs_isolated():
    """v4 kuyrugu: indirme sahte, dosya duzeni gercek. v3 dosyalari olusmamali / degismemeli."""
    import pandas as pd
    from pipeline import worker
    lc = _ffi_lc(transit=(3006.3, 4.0, 3000e-6))
    old = (worker.QUEUE, worker.read_lightcurve_from_uri, os.getcwd())
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            os.makedirs("data")
            pd.DataFrame([{"tic_id": "177", "sector": 85, "data_uri": "mast:HLSP/x_lc.fits", "exptime": 200, "tmag": 11,
                           "teff": 3700, "rad": 0.5, "logg": 4.8, "contratio": 0.01, "known": False},
                          {"tic_id": "178", "sector": 85, "data_uri": "", "exptime": 200, "tmag": 11,
                           "teff": 3700, "rad": 0.5, "logg": 4.8, "contratio": 0.01, "known": False},
                          {"tic_id": "177", "sector": 86, "data_uri": "mast:HLSP/y_lc.fits", "exptime": 200, "tmag": 11,
                           "teff": 3700, "rad": 0.5, "logg": 4.8, "contratio": 0.01, "known": False}]).to_csv("data/tic_queue_v4.csv", index=False)
            worker.QUEUE = "v4"
            calls = []
            worker.read_lightcurve_from_uri = lambda uri, timeout=25, quality_bitmask="hard": calls.append((uri, quality_bitmask)) or lc.copy()
            worker.process_batch(batch_size=10)
            files = sorted(os.listdir("data"))
            assert "cursor.txt" not in files and "scan_log.csv" not in files and "tic_queue.txt" not in files, files
            assert open("data/cursor_v4.txt").read().strip() == "3"
            # ayni TIC iki sektorde: her satir kendi uri'sini indirir; maskesiz okunur (Desat zamanlari icin)
            assert calls == [("mast:HLSP/x_lc.fits", "none"), ("mast:HLSP/y_lc.fits", "none")], calls
            log = pd.read_csv("data/scan_log_v4.csv", dtype=str)
            assert list(log["tic_id"]) == ["177", "178", "177"] and log.loc[0, "st_status"] == "st_candidate", log.T
            assert list(log["data_uri"].fillna("")) == ["mast:HLSP/x_lc.fits", "", "mast:HLSP/y_lc.fits"]
            st = pd.read_csv("data/single_transit_candidates.csv", dtype=str)
            assert list(st["tic_id"]) == ["177", "177"] and st.loc[0, "r_star"] == "0.5", st.T
            npz = [f for f in os.listdir("pending_candidates") if f.startswith("st_batch_")]
            with np.load(os.path.join("pending_candidates", npz[0])) as d:
                assert d["views"].shape == (2, 301) and abs(float(d["t_mid"][0]) - 3006.3) < 0.05
        finally:
            worker.QUEUE, worker.read_lightcurve_from_uri = old[0], old[1]
            os.chdir(old[2])

if __name__ == "__main__":
    test_recovers_injected_hot_jupiter_depth()
    test_rejects_pure_noise_and_fast_variability()
    test_fast_pulsator_is_vetoed()
    test_match_ephemeris()
    test_supersample_factor()
    test_injection_model_depth()
    test_flti_recovers_and_is_isolated()
    test_injection_respects_deadline()
    test_wotan_biweight_mask_protects_long_transit()
    test_long_transit_depth_accuracy()
    test_veto_gap()
    test_dmm_catches_single_event_and_spares_shallow_planet()
    test_dmm_end_to_end_single_event()
    test_veto_shp()
    test_same_parity_two_transits_skips_odd_even()
    test_cadence_minutes_from_data()
    test_track_b_inside_analyze()
    test_inject_scales_sap_flux()
    test_single_transit_flti_rows()
    test_process_batch_v4_outputs_isolated()
    print("OK")
