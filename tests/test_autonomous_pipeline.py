"""Otonom bulut tarama + auto-vet + Telegram + Pazar ozeti agsiz testleri."""
import datetime
import os
import tempfile

import numpy as np

from pipeline.state import (
    half_day_seed,
    batch_output_path,
    load_seen_state,
    save_seen_state,
    is_seen,
    pop_retry_items,
    record_scan_outcome,
    load_json,
)
from pipeline.auto_vet import (
    centroid_at_times,
    _sector_label,
    check_catalog_novelty,
    vet_lightcurve_physics,
    classify_candidate,
    save_candidate_plot,
    update_state_files,
)
from pipeline.telegram_notify import notify_new_ready, format_ready_message, format_bundle_complete_message
from pipeline.sunday_digest import build_sunday_digest, send_sunday_digest


def _synthetic_lc(period=3.2, t0=1.1, dur_d=0.12, depth=0.0025, odd_scale=1.0, sec_depth=0.0, v_shaped=False, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, 27.0, 200.0 / 86400.0)
    f = 1.0 + rng.normal(0.0, 0.00025, len(t))
    phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
    half_p = (dur_d / 2.0) / period
    in_tr = np.abs(phase) < half_p
    tr_num = np.round((t - t0) / period).astype(int)

    if v_shaped:
        shape = np.maximum(0.0, 1.0 - np.abs(phase) / half_p)
    else:
        shape = in_tr.astype(float)

    scale = np.where((tr_num % 2 != 0), odd_scale, 1.0)
    f = f - depth * scale * shape

    if sec_depth > 0:
        sec_mask = np.abs(np.abs(phase) - 0.5) < half_p
        f[sec_mask] -= sec_depth
    return t, f


def test_half_day_seed_and_batch_naming():
    am = datetime.datetime(2026, 12, 14, 3, 0, tzinfo=datetime.timezone.utc)
    pm = datetime.datetime(2026, 12, 14, 15, 0, tzinfo=datetime.timezone.utc)
    assert half_day_seed(pm) == half_day_seed(am) + 1

    with tempfile.TemporaryDirectory() as d:
        p1 = batch_output_path(d, "batch", am)
        assert p1.endswith("batch_20261214_03.npz")
        open(p1, "wb").close()
        p2 = batch_output_path(d, "batch", am)
        assert p2 != p1 and p2.endswith("batch_20261214_0300.npz")


def test_seen_tics_retry_never_permanently_rejects_network_error():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "seen_tics.json")
        st = load_seen_state(path)
        record_scan_outcome(st, "1001", "download_fail", sector="82", row_meta={"data_uri": "mast:test", "rad": "0.6"})
        assert not is_seen(st, "1001", "82")
        assert len(st["retry_queue"]) == 1

        save_seen_state(st, path)
        st2 = load_seen_state(path)
        items = pop_retry_items(st2, limit=10)
        assert len(items) == 1 and items[0]["tic_id"] == "1001" and items[0]["attempts"] == 1

        record_scan_outcome(st2, "1001", "sde_low", sector="82")
        assert is_seen(st2, "1001", "82")
        assert len(st2["retry_queue"]) == 0


def test_catalog_novelty_three_states():
    clean_cm = lambda tic, ra, dec, p: {"matches": [], "status": {"exofop_toi": "OK", "vsx": "OK"}}
    clean_nasa = lambda tic, ra, dec: ([], "OK")
    clean_simbad = lambda ra, dec: ([], "OK")

    r_ok = check_catalog_novelty("123", 10.0, 20.0, 3.0, clean_cm, clean_nasa, clean_simbad)
    assert r_ok["state"] == "NO_MATCH"

    fail_nasa = lambda tic, ra, dec: (None, "QUERY_FAILED: Timeout")
    r_fail = check_catalog_novelty("123", 10.0, 20.0, 3.0, clean_cm, fail_nasa, clean_simbad)
    assert r_fail["state"] == "FAILED" and "nasa_ea" in r_fail["failed_sources"]

    hit_nasa = lambda tic, ra, dec: ([{"source": "NASA-EA", "id": "WASP-46 b", "kind": "planet"}], "OK")
    r_hit = check_catalog_novelty("123", 10.0, 20.0, 3.0, clean_cm, hit_nasa, clean_simbad)
    assert r_hit["state"] == "MATCH" and r_hit["match_kind"] == "planet"


def test_physics_and_classification_ready_hold_eb_failed():
    clean_cat = {"state": "NO_MATCH", "match_kind": "none", "matches": [], "failed_sources": []}
    clean_gaia = {"status": "OK", "target": {"RUWE": 1.02}, "neighbors_21": [], "neighbors_150": []}

    # 1. Temiz READY gezegen
    t, f = _synthetic_lc(period=3.2, depth=0.0025)
    phys = vet_lightcurve_physics(t, f, 3.2, 1.1, 0.12, r_star=0.65)
    v, _ = classify_candidate(clean_cat, phys, clean_gaia)
    assert v == "READY", (v, phys)

    # 2. Odd/Even -> EB_BYPRODUCT
    t_oe, f_oe = _synthetic_lc(period=3.2, depth=0.004, odd_scale=0.35)
    phys_oe = vet_lightcurve_physics(t_oe, f_oe, 3.2, 1.1, 0.12, r_star=0.65)
    v_oe, _ = classify_candidate(clean_cat, phys_oe, clean_gaia)
    assert v_oe == "EB_BYPRODUCT"

    # 3. Secondary eclipse -> EB_BYPRODUCT
    t_sec, f_sec = _synthetic_lc(period=3.2, depth=0.003, sec_depth=0.0018)
    phys_sec = vet_lightcurve_physics(t_sec, f_sec, 3.2, 1.1, 0.12, r_star=0.65)
    v_sec, _ = classify_candidate(clean_cat, phys_sec, clean_gaia)
    assert v_sec == "EB_BYPRODUCT"

    # 4. Rp > 2.2 R_J -> EB_BYPRODUCT
    t_big, f_big = _synthetic_lc(period=3.2, depth=0.10)
    phys_big = vet_lightcurve_physics(t_big, f_big, 3.2, 1.1, 0.12, r_star=0.9)
    v_big, _ = classify_candidate(clean_cat, phys_big, clean_gaia)
    assert v_big == "EB_BYPRODUCT"

    # 5. V-shaped grazing -> HOLD
    t_v, f_v = _synthetic_lc(period=3.2, depth=0.003, v_shaped=True)
    phys_v = vet_lightcurve_physics(t_v, f_v, 3.2, 1.1, 0.12, r_star=0.65)
    v_graz, _ = classify_candidate(clean_cat, phys_v, clean_gaia)
    assert v_graz == "HOLD"

    # 6. High RUWE -> HOLD
    bad_ruwe = {"status": "OK", "target": {"RUWE": 2.4}, "neighbors_21": [], "neighbors_150": []}
    v_ruwe, _ = classify_candidate(clean_cat, phys, bad_ruwe)
    assert v_ruwe == "HOLD"

    # 7. Catalog FAILED -> FAILED (never READY!)
    fail_cat = {"state": "FAILED", "match_kind": "none", "matches": [], "failed_sources": ["simbad"]}
    v_fail, _ = classify_candidate(fail_cat, phys, clean_gaia)
    assert v_fail == "FAILED"


def test_plot_state_telegram_and_sunday_digest_dry_run():
    t, f = _synthetic_lc(period=3.2, depth=0.0025)
    phys = vet_lightcurve_physics(t, f, 3.2, 1.1, 0.12, r_star=0.65)
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    with tempfile.TemporaryDirectory() as d:
        status_p = os.path.join(d, "QUEUE_STATUS.json")
        analysis_p = os.path.join(d, "ANALYSIS.json")
        dossier_p = os.path.join(d, "DOSSIER.md")
        plot_p = os.path.join(d, "TIC_99999999.png")

        rec = {
            "tic_id": "99999999",
            "sector": "82",
            "period": 3.2,
            "period_err": phys["period_err"],
            "t0": 1.1,
            "duration_h": 2.88,
            "depth_ppm": phys["depth_ppm"],
            "rp_rearth": phys["rp_rearth"],
            "rp_rjup": phys["rp_rjup"],
            "snr": phys["snr"],
            "n_transits": phys["n_transits"],
            "odd_even_sigma": phys["odd_even_sigma"],
            "secondary_sigma": phys["secondary_sigma"],
            "verdict": "READY",
            "reasons": ["Temiz"],
            "plot_path": plot_p,
            "vetted_utc": now_utc,
        }
        save_candidate_plot(t, f, 3.2, 1.1, 0.12, rec, plot_p)
        assert os.path.exists(plot_p) and os.path.getsize(plot_p) > 2000

        qs, an = update_state_files([rec], status_p, analysis_p, dossier_p)
        assert qs["counts"]["READY"] == 1
        assert os.path.exists(dossier_p) and "99999999" in open(dossier_p, encoding="utf-8").read()

        # Telegram dry-run: READY mesaji + ExoFOP/MAST linki
        msg = format_ready_message(rec, qs)
        assert "TIC 99999999" in msg and "exofop.ipac.caltech.edu" in msg and "mast.stsci.edu" in msg
        res = notify_new_ready(qs, an, status_p, analysis_p, dry_run=True)
        assert res["sent_ready"] == ["99999999"] and not res["bundle_alerted"]

        # Paket tamamlandi alarmi (bundle_target=1 ile)
        qs["bundle_target"] = 1
        res_b = notify_new_ready(qs, an, status_p, analysis_p, dry_run=True)
        assert res_b["bundle_alerted"] is True

        # Sunday digest dry-run
        digest = build_sunday_digest(qs, an, days=7)
        assert "Haftalık Özet" in digest and "TIC 99999999" in digest
        out = send_sunday_digest(status_p, analysis_p, days=7, dry_run=True)
        assert "TIC 99999999" in out


def test_telegram_partial_failure_persists_each_success(monkeypatch, capsys):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    analysis = {"candidates": {t: {"tic_id": t, "verdict": "READY"} for t in ("1", "2", "3")}}
    sent = []

    def flaky(token, chat_id, text):
        if "TIC 2 ·" in text:
            raise RuntimeError("https://api.telegram.org/botSECRET/sendMessage 429")
        sent.append(text)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "qs.json")
        qs = {"notified_tics": [], "counts": {"READY": 3}, "bundle_target": 9}
        res = notify_new_ready(qs, analysis, status_path=path, send_text_fn=flaky)
        assert res["sent_ready"] == ["1", "3"]
        assert load_json(path, {})["notified_tics"] == ["1", "3"]
        assert "SECRET" not in capsys.readouterr().out
        sent.clear()
        notify_new_ready(load_json(path, {}), analysis, status_path=path, send_text_fn=flaky)
        assert sent == []


def test_centroid_aligned_by_time_after_cadences_dropped():
    class Col:
        def __init__(self, v):
            self.value = v

    class LC(dict):
        colnames = ["mom_centr1", "mom_centr2"]

    full_t = np.arange(10.0)
    lc = LC(mom_centr1=Col(full_t * 2), mom_centr2=Col(full_t * 3))
    lc.time = Col(full_t)
    t = full_t[[1, 2, 5, 9]]
    cx, cy = centroid_at_times(lc, t)
    assert cx.tolist() == [2.0, 4.0, 10.0, 18.0]
    assert cy.tolist() == [3.0, 6.0, 15.0, 27.0]


def test_same_tic_toi_without_period_is_match():
    def cross(tic, ra, dec, period):
        rows = [{"source": "TOI", "id": "9999.01", "same_tic": True, "within_21": True, "harmonic": None},
                {"source": "CTOI", "id": "77.01", "same_tic": False, "within_21": True, "harmonic": None}]
        return {"matches": rows, "status": {}}

    res = check_catalog_novelty("42", 10.0, 10.0, 4.3, cross_match_fn=cross,
                                nasa_fn=lambda *a: ([], "OK"), simbad_fn=lambda *a: ([], "OK"))
    assert res["state"] == "MATCH" and res["match_kind"] == "planet"
    assert [m["id"] for m in res["matches"]] == ["9999.01"]


def test_sector_label_is_integer():
    assert _sector_label(82.0) == "82"
    assert _sector_label("82") == "82"
    assert _sector_label(float("nan")) == "" and _sector_label("") == ""


def test_retry_gives_up_after_three_attempts():
    st = load_seen_state("yok.json")
    meta = {"data_uri": "mast:x"}
    for attempt in (1, 2, 3):
        record_scan_outcome(st, "5", "download_fail", "82", meta)
        items = pop_retry_items(st)
        if attempt < 3:
            assert items[0]["attempts"] == attempt
            meta = items[0]
    assert items == [] and st["seen"]["5:82"] == "gave_up_download_fail"


def test_workflow_commits_scan_before_auto_vet():
    with open(os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "nightly_hunt.yml"), encoding="utf-8") as fh:
        wf = fh.read()
    assert wf.index("git push") < wf.index("tess-planet-hunter-data.git") < wf.index("pipeline.auto_vet") < wf.index("git push -q origin main")
    assert "continue-on-error: true" in wf


def test_centroid_sigma_holds_and_large_offset_rejects():
    physics = {"ok": True, "rp_rjup": 0.2, "odd_even_sigma": 0.5, "secondary_sigma": 0.0, "secondary_ratio": 0.0,
               "snr": 10.0, "n_transits": 6, "shp": 0.2, "v_shape_ratio": 0.8}
    gaia = {"status": "OK", "target": {}, "neighbors_21": [], "neighbors_150": []}

    def verdict(sigma, offset):
        return classify_candidate({"state": "NO_MATCH"}, {**physics, "centroid_sigma": sigma, "centroid_offset_arcsec": offset}, gaia)[0]

    assert verdict(3.5, 0.1) == "READY"
    assert verdict(3.6, 0.1) == "HOLD"
    assert verdict(3.6, 2.6) == "REJECT"
    assert verdict(None, None) == "READY"


def test_data_repo_steps_are_quiet_and_check_write_access():
    with open(os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "nightly_hunt.yml"), encoding="utf-8") as fh:
        wf = fh.read()
    assert wf.index("push --dry-run -q origin HEAD:main") < wf.index("ready=true") < wf.index("pipeline.auto_vet")
    # Public log: commit ozeti plots/TIC_<id>.png adlarini basar
    save = wf[wf.index("cd auto_vet"):]
    for cmd in ("git commit -q ", "git pull -q --rebase -X theirs ", "git push -q "):
        assert cmd in save


def test_telegram_templates_are_turkish_and_hide_zero_rows():
    qs = {"counts": {"READY": 1, "HOLD": 0, "EB_BYPRODUCT": 3}, "bundle_target": 5, "annual_target": 20}
    rec = {"tic_id": "7", "sector": "82", "period": 4.3028, "rp_rearth": 2.18, "depth_ppm": 1761.9,
           "snr": 10.39, "odd_even_sigma": None}
    msg = format_ready_message(rec, qs)
    assert "Dönem: 4,30 gün · Boyut: ~2,2 Dünya yarıçapı" in msg
    assert "Derinlik: 1.762 ppm · Sinyal: 10,4σ" in msg
    assert "Tek/çift ölçülemedi" in msg
    assert "📦 Gezegen Paketi: 1 / 5  [██░░░░░░░░]" in msg

    now = datetime.datetime(2026, 12, 14, tzinfo=datetime.timezone.utc)
    digest = build_sunday_digest(qs, {"candidates": {}}, now_utc=now)
    assert "Haftalık Özet (14 Aralık)" in digest and "İnceleme bekleyen" not in digest
    qs["counts"]["HOLD"] = 2
    held = build_sunday_digest(qs, {"candidates": {}}, now_utc=now)
    assert "⏳ İnceleme bekleyen: 2" in held
    for text in (msg, digest, held, format_bundle_complete_message(qs)):
        assert not any(word in text for word in ("READY", "HOLD", "EB_", "SNR", "BYPRODUCT"))

    qs["counts"]["READY"] = 7
    assert "[██████████]" in build_sunday_digest(qs, {"candidates": {}}, now_utc=now)
