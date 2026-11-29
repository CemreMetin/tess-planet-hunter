"""Sentetik enjeksiyon testi (ag gerektirmez): python -m tests.test_injection"""
import os
import tempfile
import time
import numpy as np
import lightkurve as lk
from pipeline.worker import analyze_lightcurve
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


if __name__ == "__main__":
    test_recovers_injected_hot_jupiter_depth()
    test_rejects_pure_noise_and_fast_variability()
    test_fast_pulsator_is_vetoed()
    test_match_ephemeris()
    test_supersample_factor()
    test_injection_model_depth()
    test_flti_recovers_and_is_isolated()
    test_injection_respects_deadline()
    print("OK")
