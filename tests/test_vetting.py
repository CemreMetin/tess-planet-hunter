"""v3-vetter agsiz testleri (requirements-vet.txt ortami): python -m tests.test_vetting"""
import json
import os
import sys
import tempfile
import numpy as np
import pandas as pd

from vetting.catalogs import harmonic_ratio, match_table, summarize
from vetting.multisector import crowdsap_audit, pick_sectors, refine_bls, sector_consistency, consistency_flag
from vetting.gaia_neb import sg1_delta_m, classify_neighbors, apply_centroid_clearance
from vetting.pixel_centroid import difference_centroid
from vetting import run_dossier


def test_vetting_does_not_import_worker():
    # Ayri surec: pytest ayni surecte test_injection'i (worker'i) da yukler
    import subprocess
    code = "import sys, vetting.run_dossier; sys.exit('pipeline.worker' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0, "vetting AltaiPony'li worker'i yuklememeli"


def test_bidirectional_harmonic():
    assert harmonic_ratio(3.0, 3.02) == 1
    assert harmonic_ratio(3.0, 6.05) == 2  # %0.8
    assert harmonic_ratio(3.0, 6.1) is None  # %1.7
    assert harmonic_ratio(3.0, 1.0) == 1 / 3  # katalog daha kisa
    assert harmonic_ratio(3.0, 15.1) == 5
    assert harmonic_ratio(3.0, 18.0) is None  # 6x listede yok
    assert harmonic_ratio(3.0, np.nan) is None


def test_match_table_tic_cone_and_harmonic():
    df = pd.DataFrame({
        "TIC ID": ["100", "200", "300", "400"],
        "RA": ["06:08:25.46", "92.1061", "92.2000", "10.0"],  # sekseagesimal + derece karisik (ExoFOP TOI / CTOI)
        "Dec": ["-63:15:15.4", "-63.2700", "-63.2543", "10.0"],
        "Period (days)": ["3.2785", "1.6393", "3.2785", "3.2785"],
        "TOI": ["1.01", "2.01", "3.01", "4.01"],
    })
    m = {x["id"]: x for x in match_table(df, "TOI", "100", 92.10608, -63.254273, 3.27847, "TIC ID", "RA", "Dec", "Period (days)", "TOI")}
    assert set(m) == {"1.01", "2.01"}, m  # 2.01 ~57", 3.01 ~152" (disarida), 4.01 cok uzak
    assert m["1.01"]["same_tic"] and m["1.01"]["harmonic"] == 1
    assert not m["2.01"]["same_tic"] and m["2.01"]["harmonic"] == 0.5 and not m["2.01"]["within_21"]
    s = summarize({"matches": list(m.values()), "status": {"exofop_toi": "OK", "vsx": "QUERY_FAILED: x"}})
    assert s["known_toi"] == ["1.01"] and s["nearby_toi_harmonic"] == ["2.01"] and s["query_failed"] == ["vsx"]


def test_crowdsap_audit():
    assert crowdsap_audit([0.99, 0.98, 0.985])["warning"] is None
    assert "min CROWDSAP" in crowdsap_audit([0.75, 0.76])["warning"]
    assert "fark" in crowdsap_audit([0.97, 0.90])["warning"]
    assert crowdsap_audit([None])["warning"] == "CROWDSAP yok"


def test_pick_sectors_spread():
    secs = [(s, f"u{s}") for s in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 27, 28, 29, 30, 61, 62, 63)]
    pick = [s for s, _ in pick_sectors(secs, 8)]
    assert len(pick) == 8 and pick[0] == 1 and pick[-1] == 63 and any(s >= 27 for s in pick[1:-1])


def test_sg1_delta_m():
    assert abs(sg1_delta_m(0.01) - 5.5) < 1e-9
    assert abs(sg1_delta_m(0.002) - (-2.5 * np.log10(0.002) + 0.5)) < 1e-9
    nb = [{"Gmag": 14.0}, {"Gmag": 18.0}, {"Gmag": np.nan}]  # dm 3.67 (acik), 7.67 (> 7.25 elenir), bilinmiyor
    dm = classify_neighbors(nb, 10.333, 0.002)  # dm_max ~7.25
    assert abs(dm - 7.248) < 0.01
    assert [n["sg1"] for n in nb] == ["Needs centroid/SG1 check", "Cleared — too faint", "Needs centroid/SG1 check"]


def _synthetic_tpf(source_dims, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, 27.0, 2.0 / 1440.0)
    rows, cols = np.mgrid[0:11, 0:11]
    psf = lambda c, r: np.exp(-((cols - c) ** 2 + (rows - r) ** 2) / (2 * 0.9**2))
    target, neighbor = 20000.0 * psf(5.0, 5.0), 4000.0 * psf(7.5, 5.0)
    period, t0, dur = 3.0, 1.0, 0.12
    in_tr = np.abs(((t - t0 + 0.5 * period) % period) - 0.5 * period) < 0.5 * dur
    scale_t = np.where(in_tr & (source_dims == "target"), 0.99, 1.0)
    scale_n = np.where(in_tr & (source_dims == "neighbor"), 0.80, 1.0)
    cube = scale_t[:, None, None] * target + scale_n[:, None, None] * neighbor + 50.0
    cube = cube + rng.normal(0, 15.0, cube.shape)
    return t, cube, period, t0, dur


def test_difference_image_centroid_shift():
    t, cube, p, t0, dur = _synthetic_tpf("neighbor")
    r = difference_centroid(t, cube, p, t0, dur, target_colrow=(5.0, 5.0), n_boot=60)
    assert r["status"] == "OK" and abs(r["diff_col"] - 7.5) < 0.4, r["diff_col"]
    assert r["offset_flag"] and r["offset_arcsec"] > 30, r
    t, cube, p, t0, dur = _synthetic_tpf("target")
    r = difference_centroid(t, cube, p, t0, dur, target_colrow=(5.0, 5.0), n_boot=60)
    assert not r["offset_flag"] and r["offset_arcsec"] < 3, r


def test_refine_bls_narrow_grid():
    rng = np.random.default_rng(1)
    t = np.arange(1325.0, 1352.0, 2.0 / 1440.0)
    f = 1 + rng.normal(0, 1e-3, t.size)
    f[np.abs(((t - 1326.2 + 1.5) % 3.0) - 1.5) < 0.06] -= 0.003
    best, summary = refine_bls(t, f, np.full(t.size, 1e-3), 3.03, 0.12)  # %1 yanlis baslangic
    assert abs(best["period"] - 3.0) < 3e-3 and best["alias"] == 1.0, best
    assert abs(best["depth"] - 0.003) < 5e-4 and len(summary) == 3


def _two_sectors(depth_b, seed=5):
    """S1 + S28 (10 dk kadans), 1000 ppm gecis S1'de; S28'de depth_b."""
    rng = np.random.default_rng(seed)
    t = np.concatenate([np.arange(1325.0, 1352.0, 10 / 1440), np.arange(2036.0, 2063.0, 10 / 1440)])
    sec = np.where(t < 2000, 1, 28)
    f = 1 + rng.normal(0, 1e-3, t.size)
    P, t0, dur = 6.70338, 1326.86, 0.076
    in_tr = np.abs(((t - t0 + 0.5 * P) % P) - 0.5 * P) < 0.5 * dur
    f[in_tr & (sec == 1)] -= 1e-3
    f[in_tr & (sec == 28)] -= depth_b
    return t, f, np.full(t.size, 1e-3), sec, P, t0, dur


def test_sector_consistency_flags_single_sector_artifact():
    t, f, e, sec, P, t0, dur = _two_sectors(0.0)
    sc = sector_consistency(t, f, e, sec, P, t0, dur)
    assert sc["s_max"] == 1 and sc["z"] >= 3.0 and sc["snr_loo"] < 4.5, sc
    assert all(r["err_method"] == "random_epochs" for r in sc["table"])
    level, msg = consistency_flag(sc)
    assert level == "REJECT" and "S1" in msg and "z=" in msg


def test_sector_consistency_keeps_real_planet():
    t, f, e, sec, P, t0, dur = _two_sectors(1e-3)
    sc = sector_consistency(t, f, e, sec, P, t0, dur)
    assert sc["z"] < 3.0 and consistency_flag(sc)[0] is None, sc


def test_sector_consistency_deep_planet_systematic_floor():
    # 2 %'lik derinlikte sektorler arasi %5 fark (seyreltme) z'yi tetiklememeli
    t, f, e, sec, P, t0, dur = _two_sectors(0.019)
    f[(np.abs(((t - t0 + 0.5 * P) % P) - 0.5 * P) < 0.5 * dur) & (sec == 1)] -= 0.019
    sc = sector_consistency(t, f, e, sec, P, t0, dur)
    assert sc["z"] < 3.0, sc


def test_consistency_flag_tiers():
    base = {"s_max": 1, "depth_max_ppm": 614.0, "snr_max": 7.2, "depth_other_ppm": 518.0, "err_other_ppm": 149.0, "snr_other": 3.5}
    # TIC 237330599 benzeri: z dusuk ama diger sektorde serbest arama gurultu duzeyinde
    level, msg = consistency_flag({**base, "z": 0.52, "snr_loo": 4.28})
    assert level == "REVIEW" and "bagimsiz tekrar yok" in msg and "beklenen ~4.1" in msg, msg
    assert consistency_flag({**base, "z": 0.52, "snr_loo": 16.7})[0] is None  # TOI-4315.01 benzeri
    assert consistency_flag({**base, "z": 3.5, "snr_loo": 4.4})[0] == "REJECT"
    assert consistency_flag({**base, "z": 3.5, "snr_loo": 4.8})[0] == "REVIEW"
    assert consistency_flag({**base, "z": 3.5, "snr_loo": None})[0] == "REVIEW"
    assert consistency_flag({**base, "z": 1.0, "snr_loo": None})[0] is None

def test_single_sector_has_no_gate():
    t, f, e, sec, P, t0, dur = _two_sectors(0.0)
    s1 = sec == 1
    sc = sector_consistency(t[s1], f[s1], e[s1], sec[s1], P, t0, dur)
    assert sc["z"] is None and sc["status"] == "tek_sektor" and consistency_flag(sc)[0] is None


def _log_row(**kw):
    return {"tic_id": "77", "status": "candidate", "period": 2.7551, "t0": 3453.14, "duration_h": 1.8, "sector": 79, "data_uri": "ffi:79", **kw}


def test_params_and_discovery_sector_from_scan_logs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    v3 = pd.DataFrame([_log_row(tic_id="77", sector=5, data_uri="spoc:5"), _log_row(tic_id="88", sector=6, data_uri="spoc:6")])
    v3.to_csv("data/scan_log.csv", index=False)
    v4 = pd.DataFrame([_log_row(), _log_row(status="sde_low", period=9.9, sector=80, data_uri="ffi:80"),
                       _log_row(tic_id="99", data_uri=np.nan)])
    v4.to_csv("data/scan_log_v4.csv", index=False)
    # v4 once gelir; ayni yildizin sonraki sinyalsiz sektoru kesif satirinin yerini almaz
    assert run_dossier.params_from_logs("77") == (2.7551, 3453.14, 1.8, "scan_log_v4", [(79, "ffi:79")])
    assert run_dossier.params_from_logs("88")[3:] == ("scan_log", [(6, "spoc:6")])
    assert run_dossier.params_from_logs("99")[4] is None
    assert run_dossier.params_from_logs("11") is None


def test_run_one_always_loads_discovery_sector(monkeypatch):
    """Periyot komut satirindan gelse de kesif sektoru fite girer."""
    monkeypatch.setattr(run_dossier, "params_from_logs", lambda tic: (2.7551, 3453.14, 1.8, "scan_log_v4", [(79, "ffi:79")]))
    seen = []

    class Stop(Exception):
        pass

    def spy(tic, period=None, t0=None, dur=None, include=None):
        seen.append((period, include))
        raise Stop
    monkeypatch.setattr(run_dossier.multisector, "load_sectors", spy)
    for args in ((), (2.76, 3453.1, 2.0)):
        try:
            run_dossier.run_one("77", *args)
        except Stop:
            pass
    assert seen == [(2.7551, [(79, "ffi:79")]), (2.76, [(79, "ffi:79")])]


def test_missing_discovery_sector_is_an_error(monkeypatch):
    from vetting import multisector
    monkeypatch.setattr(multisector, "list_spoc_sectors", lambda tic, provenance="SPOC": ([(25, "a"), (51, "b"), (52, "c")], False))
    part = lambda s: (np.array([s * 30.0]), np.ones(1), np.ones(1), np.ones(1), np.array([s]))
    monkeypatch.setattr(multisector, "_load_parts", lambda uris, *a: (
        [part(s) for s, _ in uris if s != 79], {}, {s: None for s, _ in uris if s != 79}, {}))
    assert multisector.load_sectors("77", 2.7, 1.0, 0.1)["sectors"] == [25, 51, 52]
    try:
        multisector.load_sectors("77", 2.7, 1.0, 0.1, include=[(79, "ffi:79")])
    except RuntimeError as ex:
        assert "79" in str(ex)
    else:
        raise AssertionError("kesif sektoru olmadan devam edildi")


def _fake_result():
    t = np.arange(1325.0, 1352.0, 10.0 / 1440.0)
    f = 1 + np.random.default_rng(2).normal(0, 1e-3, t.size)
    f[np.abs(((t - 1326.2 + 1.5) % 3.0) - 1.5) < 0.06] -= 0.003
    cube_t, cube, p, t0, dur = _synthetic_tpf("target")
    cen = difference_centroid(cube_t, cube, p, t0, dur, target_colrow=(5.0, 5.0), n_boot=20)
    cen.update(sector=1, target_from="wcs", exovetter_centroid={"status": "unavailable"})
    par = lambda v, s: {"value": v, "sigma": s, "source": "leo"}
    r = {
        "tic": "999", "ra": 92.1, "dec": -63.2, "tmag": 10.0, "generated_utc": "2026-11-29T00:00:00+00:00",
        "vetter_version": run_dossier.VETTER_VERSION,
        "initial_ephemeris": {"period": 3.0, "t0": 1326.2, "dur_h": 2.88, "source": "cli"},
        "refined": {"alias": 1.0, "period": 3.0, "t0": 1338.2, "duration": 0.12, "depth": 0.003, "snr": 40.0},
        "aliases": [],
        "multisector": {"sectors": [1], "all_sectors": [1], "n_available": 1, "crowdsap": {1: 0.99},
                        "crowdsap_audit": crowdsap_audit([0.99]), "has_spoc_dv": False},
        "catalog": {"matches": [], "status": {"exofop_toi": "OK", "vsx": "QUERY_FAILED: Timeout"}},
        "flux": {"leo_status": "OK", "leo_metrics": {"MES": 40.0, "sig_dep": 0.5}, "leo": {"FA": [], "FP": [], "errors": []},
                 "lpp": {"status": "OK", "norm_lpp": 1.2, "pass": True}, "star": {"u1": 0.4, "u2": 0.2}, "tlc": None,
                 "params": {"period": par(3.0, 1e-5), "t0": par(1338.2, 4e-4), "depth_ppm": par(3000.0, 60.0), "dur_h": par(2.88, 0.05)}},
        "gaia": {"status": "OK", "target": {"source_id": "1", "ra": 92.1, "dec": -63.2, "Gmag": 10.3, "RUWE": 0.9, "IPDfmp": 0, "NSS": 0},
                 "flags": [], "dm_sg1": 6.8, "neighbors_21": [],
                 "neighbors_150": [{"source_id": "2", "ra": 92.105, "dec": -63.2, "sep_arcsec": 8.1, "Gmag": 18.8, "delta_mag": 8.5, "sg1": "Cleared — too faint"}]},
        "centroid": cen,
    }
    r["catalog_summary"] = summarize(r["catalog"])
    return r, {"time": t, "flux": f}


def test_decision_and_outputs():
    r, ms = _fake_result()
    r["verdict"] = run_dossier.decide(r)
    assert r["verdict"]["decision"] == "REVIEW" and any("vsx" in x for x in r["verdict"]["review"]), r["verdict"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = run_dossier.write_outputs(r, ms, tmp)
        with open(os.path.join(folder, "vetting.json"), encoding="utf-8") as fh:
            js = json.load(fh)
        assert js["verdict"]["decision"] == "REVIEW" and "diff_image" not in js["centroid"]
        md = open(os.path.join(folder, "dossier.md"), encoding="utf-8").read()
        assert "**Karar: REVIEW**" in md and "BJD_TDB" in md and "QUERY_FAILED" in md
        assert os.path.getsize(os.path.join(folder, "diagnostic_sheet.png")) > 20000
    r["multisector"].update(sectors=[1, 82], all_sectors=[1])
    assert "TESS-SPOC FFI (S82)" in run_dossier.exofop_note(r)
    r["multisector"]["sectors"] = [1]
    assert "FFI" not in run_dossier.exofop_note(r)
    r["catalog"]["status"]["vsx"] = "OK"
    r["catalog_summary"] = summarize(r["catalog"])
    assert run_dossier.decide(r)["decision"] == "PASS"
    r["catalog"]["matches"] = [{"source": "TESS-EB", "id": "999", "same_tic": True, "within_21": True, "harmonic": 1}]
    r["catalog_summary"] = summarize(r["catalog"])
    assert run_dossier.decide(r)["decision"] == "REJECT"
    r["catalog"]["matches"] = []
    r["catalog_summary"] = summarize(r["catalog"])
    t, f, e, sec, P, t0, dur = _two_sectors(0.0)
    r["sector_consistency"] = sector_consistency(t, f, e, sec, P, t0, dur)
    v = run_dossier.decide(r)
    assert v["decision"] == "REJECT" and any("Tek-sektor" in x for x in v["reject"]), v
    with tempfile.TemporaryDirectory() as tmp:
        folder = run_dossier.write_outputs(r, ms, tmp)
        js = json.load(open(os.path.join(folder, "vetting.json"), encoding="utf-8"))
        assert js["sector_consistency"]["z"] >= 3 and len(js["sector_consistency"]["table"]) == 2
        md = open(os.path.join(folder, "dossier.md"), encoding="utf-8").read()
        assert "## Sektor tutarliligi" in md and "LOO SNR" in md


def test_centroid_clearance_and_vsx_planet():
    g = {"neighbors_150": [{"sep_arcsec": 3.0, "sg1": "Needs centroid/SG1 check"}, {"sep_arcsec": 17.2, "sg1": "Needs centroid/SG1 check"}]}
    r = apply_centroid_clearance(g, {"status": "OK", "offset_flag": False, "offset_arcsec": 1.9, "sigma_arcsec": 0.93})
    assert abs(r - 4.69) < 0.01 and g["neighbors_150"][0]["sg1"].startswith("Needs") and g["neighbors_150"][1]["sg1"].startswith("Cleared")
    assert apply_centroid_clearance(g, {"status": "OK", "offset_flag": True, "offset_arcsec": 30, "sigma_arcsec": 1}) is None
    s = summarize({"matches": [{"source": "VSX", "id": "WASP-46", "Type": "EP", "within_21": True, "same_tic": False, "harmonic": 1},
                               {"source": "VSX", "id": "V1", "Type": "DSCT", "within_21": True, "same_tic": False, "harmonic": 2}], "status": {}})
    assert s["known_toi"] == ["VSX:WASP-46 (EP)"] and s["variable_match"] == ["V1 (DSCT)"], s



def test_vsx_rows_with_period_survive_cfa_mirror(monkeypatch):
    """CfA aynasi, sutunlar adla istendiginde periyodu olan satirlari atiyor: TIC 236757688 yanindaki EA boyle kacti."""
    from astropy.table import Table
    from vetting import catalogs

    class CfaMirror:
        columns = None

        def query_region(self, c, radius, catalog):
            if catalog != "B/vsx/vsx" or "Period" in self.columns:
                return {}
            return {catalog: Table({"Name": ["TYC 4433-413-1"], "Type": ["EA"], "Period": [4.437542], "_r": [43.9]})}

    monkeypatch.setattr(catalogs, "_vizier", lambda: [CfaMirror()])
    monkeypatch.setattr(catalogs, "load_exofop", lambda name: (None, "OK"))
    monkeypatch.setattr(catalogs, "load_tess_ebs", lambda: (None, "OK"))
    r = catalogs.cross_match("236757688", 272.6687, 70.9946, 2.21876)
    assert [(m["id"], m["harmonic"]) for m in r["matches"]] == [("TYC 4433-413-1", 2)], r
    assert summarize(r)["variable_match"] == ["TYC 4433-413-1 (EA)"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("OK")
