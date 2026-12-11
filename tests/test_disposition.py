"""scripts.disposition_v4 rules on synthetic events: python -m pytest tests/test_disposition.py"""
import numpy as np

from scripts.disposition_v4 import periodic_category, st_category

DUR = 2.0 / 24


def _event(bump=False, bkg_hump=False, t_mid=10.0, depth=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(8.0, 12.0, 200 / 86400)
    flux = 1 + rng.normal(0, 5e-4, len(t))
    flux[np.abs(t - t_mid) < DUR / 2] -= depth
    bkg = 0.3 + rng.normal(0, 2e-4, len(t))
    c1, c2 = 100 + rng.normal(0, 1e-3, len(t)), 200 + rng.normal(0, 1e-3, len(t))
    if bump:  # moving object 3 h before the event
        g = np.exp(-0.5 * ((t - t_mid + 0.12) / 0.02) ** 2)
        flux += 0.1 * g
        c1 += 0.03 * g  # real case: ~0.05 px excursion on ~0.002 px noise
    if bkg_hump:
        bkg += 0.01 * np.exp(-0.5 * ((t - t_mid) / 0.03) ** 2)
    return t, flux, bkg, c1, c2


def test_clean_event_is_pc():
    assert st_category(*_event(), 10.0, DUR, 12.0, 3.0, 3.0)[0] == "pc"


def test_moving_object_is_asteroid():
    assert st_category(*_event(bump=True), 10.0, DUR, 12.0, 3.0, 3.0)[0] == "asteroid"


def test_background_hump_is_background():
    assert st_category(*_event(bkg_hump=True), 10.0, DUR, 12.0, 3.0, 3.0)[0] == "background"


def test_gap_edge_and_noise():
    t, f, b, c1, c2 = _event()
    keep = t < 10.2  # data stop 4.8 h after mid-event
    assert st_category(t[keep], f[keep], b[keep], c1[keep], c2[keep], 10.0, DUR, 12.0, 3.0, 3.0)[0] == "gap_edge"
    assert st_category(t, f, b, c1, c2, 10.0, DUR, 12.0, 9.0, 3.0)[0] == "noise"


def test_periodic_tiers():
    assert periodic_category(6.0, None)[0] == "FA"
    assert periodic_category(20.0, {"decision": "REJECT", "reject": ["LEO FP: secondary: FP"], "review": []})[0] == "EB"
    assert periodic_category(20.0, {"decision": "REJECT", "reject": ["Fark goruntusu merkezi hedeften 25\""], "review": []})[0] == "NEB"
    assert periodic_category(20.0, {"decision": "REVIEW", "reject": [], "review": ["RUWE=1.3"]})[0] == "PC"


def test_second_event_in_sector_is_noise():
    assert st_category(*_event(), 10.0, DUR, 12.0, 3.0, 11.0)[0] == "noise"


def test_gap_step_is_gap_edge_not_asteroid():
    t, f, b, c1, c2 = _event()
    keep = (t < 10.1) | (t > 10.3)  # 4.8 h gap right after the event, with a level step across it
    f, c1 = f + 0.01 * (t > 10.3), c1 + 0.02 * (t > 10.3)
    assert st_category(t[keep], f[keep], b[keep], c1[keep], c2[keep], 10.0, DUR, 12.0, 3.0, 3.0)[0] == "gap_edge"


def test_edge_distance_and_wilson():
    from scripts.completeness_v4 import wilson
    from scripts.disposition_v4 import edge_distance
    t = np.concatenate([np.arange(0, 5, 0.01), np.arange(5.2, 10, 0.01)])  # 0.2 d gap after t = 4.99
    assert abs(edge_distance(t, 4.0) - 0.99) < 1e-9
    assert abs(edge_distance(t, 6.0) - 0.8) < 1e-9
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi and abs((0.5 - lo) - (hi - 0.5)) < 1e-12
