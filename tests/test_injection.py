"""Sentetik enjeksiyon testi (ag gerektirmez): python -m tests.test_injection"""
import numpy as np
import lightkurve as lk
from pipeline.worker import analyze_lightcurve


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


if __name__ == "__main__":
    test_recovers_injected_hot_jupiter_depth()
    test_rejects_pure_noise_and_fast_variability()
    print("OK")
