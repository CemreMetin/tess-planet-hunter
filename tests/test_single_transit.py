"""Tek gecis dedektoru sentetik testleri (ag gerektirmez): python -m tests.test_single_transit"""
import time
import numpy as np
from pipeline import single_transit as st

CAD = 200.0 / 86400.0
T_TR = 2006.3


def _lc(seed=0, transit=None, noise=1e-3, r_star=0.5):
    """27 g, 200 s, 13.0-14.0 arasi downlink boslugu, 5 g periyotlu %0.3 yildiz degiskenligi."""
    rng = np.random.default_rng(seed)
    t = np.arange(2000.0, 2027.0, CAD)
    t = t[(t < 2013.0) | (t > 2014.0)]
    f = 1.0 + 0.003 * np.sin(2 * np.pi * t / 5.0) + rng.normal(0, noise, t.size)
    if transit:
        tm, dur_h, depth = transit
        f[np.abs(t - tm) < 0.5 * dur_h / 24] -= depth
    return t, f


def _run(t, f, r_star=0.5, **kw):
    flat = st.detrend(t, f, st.duration_grid(r_star)[-1] / 24)
    return st.search(t, flat, r_star=r_star, **kw)


def test_recovers_single_transit():
    r = _run(*_lc(transit=(T_TR, 4.0, 2000e-6)))
    assert r["status"] == "st_candidate", r
    assert abs(r["t_mid"] - T_TR) < 0.05 and r["dur_h"] in (2.5, 4.0, 6.0) and abs(r["depth_ppm"] - 2000) < 400, r
    assert r["ses"] > r["ses_inv"] and r["tag"] == "", r


def test_pure_noise_is_not_candidate():
    for seed in range(5):
        r = _run(*_lc(seed=seed))
        assert r["status"] != "st_candidate", r


def test_gap_edge_dip_excluded_before_peak_pick():
    r = _run(*_lc(transit=(2014.2, 4.0, 3000e-6)))
    assert r["status"] != "st_candidate" and not abs(r["t_mid"] - 2014.2) < 0.5, r
    # Kenar artefakti ayni sektordeki gercek gecisi golgelememeli
    t, f = _lc(transit=(T_TR, 4.0, 2000e-6))
    f[(t > 2014.0) & (t < 2014.3)] -= 3000e-6
    r = _run(t, f)
    assert r["status"] == "st_candidate" and abs(r["t_mid"] - T_TR) < 0.05, r


def test_short_downlink_gap_edge_excluded():
    """S85/86 0.21 g downlink boslugu sol kenarindaki artefakt dislanmali."""
    t, f = _lc()
    gap_start = 2019.6
    keep = (t < gap_start) | (t > gap_start + 0.21)
    t, f = t[keep], f[keep]
    f[(t > gap_start - 0.15) & (t < gap_start)] -= 4000e-6
    r = _run(t, f)
    assert r["status"] != "st_candidate" and not abs(r["t_mid"] - (gap_start - 0.07)) < 0.5, r


def test_two_point_spike_rejected():
    t, f = _lc()
    i = int(np.searchsorted(t, T_TR))
    f[i:i + 2] -= 0.05
    r = _run(t, f)
    assert r["status"] == "st_spike", r


def test_asymmetric_ramp_rejected():
    t, f = _lc()
    ramp = (t > T_TR - 0.2) & (t < T_TR)  # yavas inis + ani donus (flare sonrasi / sistematik rampa)
    f[ramp] -= 6000e-6 * (t[ramp] - (T_TR - 0.2)) / 0.2
    r = _run(t, f)
    assert r["status"] in ("st_asymmetric", "st_step"), r


def test_background_spike_rejected():
    t, f = _lc(transit=(T_TR, 4.0, 2000e-6))
    bkg = 100.0 + np.random.default_rng(1).normal(0, 1.0, t.size)
    bkg[np.abs(t - T_TR) < 2.0 / 24] += 20.0
    r = _run(t, f, bkg=bkg)
    assert r["status"] == "st_background", r



def test_background_bump_on_steep_slope_rejected():
    """TIC 77355986 deseni: sacilan isik egimi (~60 e/s/g) uzerinde olay aninda kucuk yerel yapi."""
    t, f = _lc(transit=(T_TR, 2.5, 3000e-6))
    rng = np.random.default_rng(4)
    slope = 1000.0 - 60.0 * (t - 2000.0) + rng.normal(0, 2.0, t.size)
    assert _run(t, f, bkg=slope)["status"] == "st_candidate"  # egim tek basina veto etmez
    bump = slope.copy()
    bump[np.abs(t - (T_TR + 0.02)) < 0.3 / 24] += 12.0
    r = _run(t, f, bkg=bump)
    assert r["status"] == "st_background" and r["bkg_z"] > 4.0, r

def test_sap_missing_dip_rejected():
    t, f = _lc(transit=(T_TR, 4.0, 2000e-6))
    sap = st.detrend(t, _lc()[1], 0.25)  # SAP'ta dip yok: PDC artefakti
    r = _run(t, f, sap=sap)
    assert r["status"] == "st_sap_missing", r


def test_momentum_dump_window_excluded():
    t, f = _lc(transit=(T_TR, 4.0, 2000e-6))
    t_dump = 2017.6
    f[np.abs(t - t_dump) < 0.75 / 24] -= 4000e-6  # dump'a oturan 1.5 sa'lik artefakt, gercek gecisten derin
    q = np.zeros(t.size, dtype=int)
    q[int(np.searchsorted(t, t_dump))] = 32
    dumps = st.dump_times(t, q)
    assert dumps.size == 1
    assert abs(_run(t, f)["t_mid"] - t_dump) < 0.05  # dump bilgisi yoksa artefakt en guclu olay
    r = _run(t, f, dumps=dumps)
    assert r["status"] == "st_candidate" and abs(r["t_mid"] - T_TR) < 0.05, r


def test_duration_ceiling_from_density():
    assert st.max_duration_h(1.0) > 10.0 > st.max_duration_h(0.3)
    assert st.duration_grid(0.3)[-1] < 10.0 and st.duration_grid(1.0)[-1] == 10.0


def test_no_fixed_depth_cap_but_radius_cap():
    r = _run(*_lc(transit=(T_TR, 2.5, 0.06), r_star=0.4), r_star=0.4)  # Jupiter / 0.4 R_sun ~ %6
    assert r["status"] == "st_candidate" and r["rp_rearth"] < 22, r
    r = _run(*_lc(transit=(T_TR, 2.5, 0.10)), r_star=0.8)
    assert r["status"] == "st_too_big", r


def test_inverted_calibration_needs_flare_mask_first():
    """Flare'ler -flux'ta dip gibi gorunur: maskelemeden once ses_inv sismeli, sonra gercek gecis gecmeli."""
    t, f = _lc(transit=(T_TR, 2.5, 2000e-6))
    flare = np.zeros(t.size, dtype=bool)
    for tf in (2002.1, 2004.7, 2009.9, 2017.3, 2021.8):
        k = (t >= tf) & (t < tf + 0.04)
        f[k] += 0.02 * np.exp(-(t[k] - tf) / 0.01)
        flare |= (t >= tf - 0.01) & (t < tf + 0.06)
    raw = _run(t, f)
    masked = _run(t[~flare], f[~flare])
    assert raw["status"] == "st_inverted" and raw["ses_inv"] > raw["ses"], raw
    assert masked["status"] == "st_candidate" and masked["ses_inv"] < masked["ses"], masked


def test_speed():
    t, f = _lc(transit=(T_TR, 4.0, 2000e-6))
    _run(t, f)  # numba isinmasi
    t0 = time.perf_counter()
    for _ in range(3):
        _run(t, f)
    dt = (time.perf_counter() - t0) / 3
    print(f"  detrend + search: {dt:.3f} s / yildiz ({t.size} kadans)")
    assert dt < 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("OK")
