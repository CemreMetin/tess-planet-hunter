# Gezegen Avcısı v4 Blueprint — Fresh-Sector M/K Dwarf + Single-Transit Hunter

> **Status:** Design Spec (Ready for Implementation)  
> **Date:** 2026-12-09  
> **Motivation:** After `v3` scanned 3,295 stars (`cursor = 3295`) and blindly recovered 4 confirmed Hot Jupiters (`WASP-119 b`, `WASP-46 b`, `WASP-112 b`, `WASP-111 b`) + 1 NASA Sub-Neptune PC (`TOI-4315.01`), Hunt #2 proved the pipeline works — **but** revealed why novel CTOIs are rare in the current setup:
> 1. `scripts/build_queue.py` filled all 10,000 queue slots from **2018 Sector 1 SPOC 2-min** stars — the most heavily mined dataset in TESS history.
> 2. Single-sector BLS (`0.5–12 d`) is 100% blind to **long-period / single-transit planets (`P > 13 d`)**, which are the #1 source of real independent CTOIs on ExoFOP.
> 3. Hunt #2 forensics (`TIC 290078690`, `TIC 237330599`) uncovered a subtle Phase B failure mode: a `6.5–7.1σ` Sector-1-only artifact can comb-tooth phase-lock onto a `~1.5σ` noise dip in Sector 28 and pass 2-sector LEO-Vetter with `0 FP` and `LPP < 2.5`.

---

## Revision 1 — Approved Changes (2026-12-09, supersedes the body below where they conflict)

**Verified facts (MAST, WASP-46 / TIC 231663901):** TESS-SPOC light curves live under `obs_collection="HLSP"`, `provenance_name="TESS-SPOC"` (`obs_collection="TESS"` returns 0 rows). URI pattern `mast:HLSP/tess-spoc/sNNNN/target/.../hlsp_tess-spoc_tess_phot_<tic16>-sNNNN_tess_v1_lc.fits`. Cadence 1800 s (S1–26), 600 s (S27–55), 200 s (S56+). Files carry `SAP_FLUX`, `SAP_BKG`, `QUALITY`, `MOM_CENTR1/2`; headers carry `RADIUS`, `TEFF`, `LOGG`, `CROWDSAP`.

**Step 1 — Sector-consistency gate (SPOC only; FFI depth rows arrive with the shared product helper in Step 3)**
- Per-sector depth table at the refined ephemeris; depth error is **empirical** (same box at random out-of-transit phases), not `σ/√n`, so red noise is included.
- `z = (d_max − d_other) / √(e_max² + e_other² + (0.10·d_max)²)`; the 10 % floor absorbs cross-sector dilution / PDC systematics so deep real planets are not flagged.
- Leave-one-out: `refine_bls` (±2 %, alias ×1) on the other sectors only → `snr_loo`.
- Deterministic decision: `z ≥ 3` → REVIEW; `z ≥ 3` and `snr_loo < 4.5` → REJECT. Table, `z`, `snr_loo` written to `vetting.json` and `dossier.md`.
- Acceptance controls: TIC 290078690, TIC 237330599 flagged; WASP-46 b (TIC 231663901) and TOI-4315.01 (TIC 139148528) not REJECT.

**Step 2 — Single-transit detector**
- O(N) cumulative-sum box filter per duration; `SES = (baseline − box) / (1.4826·MAD(box series))` (red-noise aware). Uniqueness and noisy-star reject come from peak counts on the same series.
- Threshold calibrated on inverted flux (`−flux`), run **after** flare masking (otherwise M-dwarf flares become fake dips in `−flux`).
- Guards in σ units: half-box symmetry `|dL−dR|/√(eL²+eR²) ≤ 3`, same for OOT step; spike guard = SNR still above threshold after dropping the 2 lowest in-box points.
- Momentum-dump veto from the raw `QUALITY` array (read unmasked, apply hard mask in code, keep desat timestamps).
- Implemented (`pipeline/single_transit.py`): segment edges (±0.5 d) and dump windows (box ± 1 h) are **excluded before the peak pick**, in both `flux` and `−flux`. Vetoing after the pick let edge artifacts steal the top peak and hide real transits; a ±T_max dump window removed ~⅓ of S67 (11 dumps). Pure white noise: max dip SES 3.1–3.7 vs `−flux` 3.4–4.5. Real TESS-SPOC 200 s (WASP-46 S67): 0.12 s/star warm.
- Per-star duration ceiling from `ρ★` (`T_max` at P ≈ 1–2 yr, b = 0). No fixed 5 % depth cap; keep `Rp ≤ 22 R⊕` with TIC radius.
- Cadence read from data (`TIMEDEL` / `median(diff(t))`), never hard-coded (also fixes `injection.CADENCE_MIN` and AltaiPony `N3`).
- Acceptance = measured end-to-end s/star on a 20-star smoke test (budget ≈ 7 s/star).

**Step 3 — Queue + worker**
- `build_queue_v4` writes a CSV queue `tic_id,sector,data_uri,tmag,teff,rad` (HLSP query); the worker downloads `data_uri` directly (no per-night MAST URL query). Queue selected by env var; workflow commits the v4 cursor.
- Drop `lumclass` filter (`rad ≤ 0.80` already removes giants); drop NaN radii; exclude `tess_ebs.csv` and SPOC-DV TCE stars.
- Stellar `rad`/`teff` from the queue CSV take precedence over FITS headers.
- Vetter FFI support (shared SPOC + TESS-SPOC product helper) ships with this step.
- Expectation: Track A mostly re-finds TOIs (QLP / SPOC-FFI already search Tmag ≤ 13.5); Track B is the discovery engine.

- Implemented: `scripts/build_queue_v4.py` → `data/tic_queue_v4.csv` (S85–S86, 6,667 M/K dwarfs, 3 known controls). TESS-SPOC HLSP is released only up to **S86** as of 2026-12 (S87+ return 0 rows); ~160k targets/sector, ~3.5 % pass the M/K cut.
- Worker `QUEUE=v4`: per-row `data_uri`, unmasked read → Desat times → hard mask in code; outputs `scan_log_v4.csv` (+`st_*` columns), `single_transit_candidates.csv`, `st_injection_log.csv`, `pending_candidates/st_batch_*.npz`; v3 files untouched.
- Calibration (125 S85/86 stars, AltaiPony on): `ses_inv` median 4.4, p90 7.9, p95 10.2, max 18.9 → `SES_MIN = 8.0` (0 false candidates after vetoes). Background veto changed to peak |residual| after a local quadratic (mean/√n flagged TOI-1899 b at 3.5–5.6; peak: planet 0.8–1.1, scattered-light systematic 4.8) → `BKG_Z_MAX = 4.0`.
- Positive control TOI-1899 b (TIC 172370679, TESS-SPOC 200 s): recovered in S81 (3515.560 vs 3515.555 predicted) and S82 (3544.644 vs 3544.645); S75 transit sits 0.04 d before a data gap → excluded by the 0.5 d edge rule (known recall cost).
- Throughput: ~16 s/star end-to-end incl. FLTI (download 2.2 s, AltaiPony 6 s, BLS 2 s, Track B 0.1 s) → ~130–190 stars per 35-min night.

**Step 4 — Single-transit dossier mode: PARKED** until CI produces a real single-transit candidate (needs TESSCut centroid; QLP out of scope).

---

## Architecture Overview (3 Pillars)

```text
Pillar 1: Smart Queue (scripts/build_queue_v4.py)
  Fresh Sectors (S80–S105+, 2024–2026) + TESS-SPOC 200s FFI + M/K Dwarfs (Teff<=5200K, R*<=0.80 R_sun, Tmag<=13.5)
          │
          ▼
Pillar 2: Dual-Mode Cloud Worker (v4, 35-min GitHub Actions budget, zero PyTorch)
  Download 1 fresh sector LC (QUALITY == 0)
    ├──► Track A: Existing v3 Periodic BLS (0.5–12 d, wotan 0.75 d)
    └──► Track B: NEW Single-Transit Hunter (dur 1.5–10 h, wotan 2.0 d, SNR>=9, anti-systematic vetos)
          │
          ▼
Pillar 3: Phase B.2 Local CTOI Vetter (vetting/)
  ├──► Auto Per-Sector Depth Consistency Gate + TESS-SPOC FFI fallback (kills S1-only artifacts)
  └──► Single-Transit Dossier Mode (searches all other sectors for 2nd transit, P_min from rho_*, TPF centroid)
```

---

## Pillar 1 — Fresh-Sector M/K Dwarf Queue (`scripts/build_queue_v4.py`)

### Why M & K Dwarfs in Fresh FFI Sectors?
- **3–6× deeper transits:** A `2.5 R_Earth` Sub-Neptune around a Solar star (`1.0 R_sun`) is `~520 ppm` (buried in single-sector noise); around a `0.55 R_sun` K/M dwarf it is **`~1,730 ppm`** (slam-dunk detection in a single 27-day sector!).
- **Under-searched territory:** Recent sectors (**Sectors 80–105+**, 2024–2026) and **200-second `TESS-SPOC` FFI** targets have far less human/citizen-science coverage than 2018 Sector 1 2-min SPOC.

### Specification (`scripts/build_queue_v4.py`)
1. Query MAST for `obs_collection="HLSP"` + `provenance_name="TESS-SPOC"` (and `obs_collection="TESS"` + `provenance_name="SPOC"`), `dataproduct_type="timeseries"`, `sequence_number` in recent sectors (configurable `--sectors 80-105`, default latest available).
2. Prefer targets that have **`TESS-SPOC` 200s FFI** light curves and are **NOT** already in `data/catalog_cache/toi.csv` or `ctoi.csv` (optional `--keep-controls 0.02` to keep 2% known TOIs as blind recall checks).
3. Cross-match TIC IDs in batches against **TIC v8** (`astroquery.mast.Catalogs.query_criteria(catalog="TIC", ID=...)`) and filter:
   - `Teff <= 5200` (K and M dwarfs)
   - `rad <= 0.80` (`R_sun`)
   - `Tmag <= 13.5` (enough photons for 200s cadence)
   - `contratio <= 0.25` (avoid crowded galactic-plane NEB traps)
   - `lumclass != "GIANT"` (explicitly reject red giants with low Teff!)
4. Save to `data/tic_queue_v4.txt` (with metadata columns `tic_id,target_sector,provenance,tmag,teff,rad` or plain TIC list + companion `data/tic_meta_v4.csv`) and initialize `data/cursor_v4.txt` to `0`.
   - **Important:** Do NOT overwrite `data/tic_queue.txt` or `data/cursor.txt` so v3 history stays intact.

---

## Pillar 2 — Dual-Mode Cloud Worker (`pipeline/single_transit.py` + `pipeline/worker.py`)

### Constraints (Hard Rules)
- Must stay inside **35-minute CI wall-clock budget** (`ubuntu-latest`, Python 3.10, `requirements-worker.txt` — **no PyTorch**).
- Must keep `chunk_size=25`, `Observations.TIMEOUT=60`, 3 retries with backoff in `pipeline/preprocessing.py`.
- Support both `SPOC` (120s) and `TESS-SPOC` (200s) light curves in `pipeline/preprocessing.py`:
  - Add `provenance` parameter (`"SPOC"` or `"TESS-SPOC"`), select the **latest** (or queue-specified) sector instead of always Sector 1 when running `v4`.
  - Keep `QUALITY == 0` hard bitmask (`quality_bitmask="hard"`).

### New Module: `pipeline/single_transit.py`
Fast, pure NumPy/SciPy matched-filter single-transit detector (`< 0.15 s/star`) running on the **same downloaded light curve** right after Track A (BLS):

1. **Wide-Window Detrending (Critical!):**
   - Track A uses `wotan` biweight `window_length = 0.75 d`, which crushes 5–10 hour long-period transits.
   - Track B MUST run a separate `wotan` biweight pass with **`window_length = 2.0 d`** (or `1.5 d` if `P_rot` is fast) on the flare-masked, `QUALITY == 0` light curve.
   - **No downward sigma clipping** (same rule as v3: never clip deep single transits!).
2. **Box Matched-Filter Scan:**
   - Duration grid: `DUR_GRID_H = [1.5, 2.5, 4.0, 6.0, 8.0, 10.0]` hours.
   - Slide box center `t_mid` across valid timestamps (step = `0.25 * dur` or cadence grid).
   - For each `(t_mid, dur)`:
     - `in_mask`: `|t - t_mid| < 0.5 * dur`
     - `oot_mask`: `0.75 * dur < |t - t_mid| < 4.0 * dur` (local out-of-transit baseline)
     - Require minimum cadences inside transit: `n_in >= max(8, int(0.6 * expected_cadences))` and `n_oot >= 30`.
     - Robust noise estimate: `sigma_oot = 1.4826 * MAD(flux[oot_mask])`.
     - `depth = median(flux[oot_mask]) - mean(flux[in_mask])` (and also compute `median(flux[in_mask])` to reject 1–2 point outliers!).
     - `snr = depth / (sigma_oot / sqrt(n_in))`.
   - Select the highest-SNR event `(t_mid, dur, depth, snr)`.
3. **Mandatory Single-Transit Anti-Systematic Vetos (all logged with explicit `st_status`):**
   - **SNR & Depth Gate:** `snr >= 9.0`, `depth_ppm >= 500`, `depth_ppm <= 50_000` (5%), implied `Rp <= 22 R_Earth`.
   - **Outlier/Spike Guard:** `median_depth / mean_depth >= 0.60` (kills 1–2 cadence cosmic-ray/glitch drops where mean drops but median doesn't).
   - **Gap & Edge Guard:**
     - Reject if `t_mid` is within `0.5 d` of sector start, sector end, or any internal data gap `> 0.3 d` (TESS mid-sector downlink gap!).
     - Reject if `max(diff(t[in_mask])) > 0.05 d` (internal hole inside the transit).
   - **Symmetry Guard (Kills flare-recovery / step-function / momentum-dump ramps):**
     - Split `in_mask` into left half (`t < t_mid`) and right half (`t >= t_mid`).
     - Require both halves positive and `|depth_L - depth_R| / max(depth_L, depth_R) <= 0.50`.
     - Also check local OOT baseline step: `|median(oot_left) - median(oot_right)| / depth <= 0.35`.
   - **SAP vs PDCSAP & Background Guard:**
     - Require dip to exist in raw `SAP_FLUX` too (`sap_depth / pdc_depth >= 0.50`), when `SAP_FLUX` is available.
     - Reject if `SAP_BKG` spikes during the transit (`bkg_z >= 3.5`).
   - **Uniqueness Guard:**
     - Mask `|t - t_mid| < 2.5 * dur`, find 2nd-highest dip `snr_2nd`.
     - If `snr_2nd >= 0.7 * snr` and `snr_2nd >= 7.0`: flag as `multi_dip_candidate` (likely a 2-transit long-period planet — **EVEN BETTER**, keep it with a special tag!).
     - If `>= 4` dips exceed `0.65 * snr`: reject as `st_noisy_star` (red noise / active star / pulsator).
4. **Outputs & FLTI Validation:**
   - Log every passing single-transit candidate to `data/single_transit_candidates.csv` (`tic_id, sector, provenance, t_mid, dur_h, depth_ppm, snr, snr_2nd, rp_rearth, sap_ratio, bkg_z, symmetry, pipeline_version, run_utc`) and save a zoom-in cutout (`±1.5 d` around `t_mid`) to `pending_candidates/st_batch_YYYYMMDD_HHMM.npz`.
   - Add **5% isolated Single-Transit FLTI** (`batman` single transit with `dur ∈ [2, 9] h`, `depth ∈ [800, 10000] ppm`) to `pipeline/injection.py` so we measure true single-transit recall and veto false-drop rate on real CI light curves!
   - Bump `PIPELINE_VERSION = "v4"`.

---

## Pillar 3 — Phase B.2 Local CTOI Vetter Upgrades (`vetting/`)

### Upgrade 3A — Auto Per-Sector Depth Consistency Gate (`vetting/multisector.py` + `vetting/run_dossier.py`)
Directly solves the `TIC 290078690` & `TIC 237330599` Sector-1-only false-positive mode discovered in Hunt #2:
1. **FFI Sector Fallback:** When `SPOC` 2-min only has `<= 2` sectors, automatically query & append additional non-overlapping `TESS-SPOC` (200s/600s) sectors in `multisector.py` (with `author` recorded per sector).
2. **Per-Sector Independent Depth Table:** For every sector `s`, compute `(n_transits_s, depth_s, err_s, snr_s)` at the refined `(P, T0, dur)` and write it to `vetting.json` and `dossier.md`.
3. **Consistency Gate in `decide(r)`:**
   - Identify `s_max` (sector with highest SNR) and compute combined `depth_other`, `err_other`, `snr_other` across all **other** sectors (`s != s_max`).
   - If `len(sectors) >= 2` and `snr_max >= 5.0` while `snr_other < 2.0` AND `expected_snr_other = depth_max / err_other >= 4.0`:
     - Add explicit `REJECT` (or high-priority `REVIEW`): `"Tek-sektor artefakti: S{s_max} {depth_max:.0f} ppm ({snr_max:.1f}σ), diger sektorler {depth_other:.0f} ± {err_other:.0f} ppm ({snr_other:.1f}σ)"`.

### Upgrade 3B — Single-Transit Dossier Mode (`vetting/run_dossier.py --single-transit`)
When invoked with `--single-transit --t0 <BTJD> --duration_h <D>`:
1. Download **all available** `SPOC` + `TESS-SPOC` + `QLP` sectors for the TIC.
2. **2nd-Transit Search:** Run `pipeline.single_transit` on all *other* sectors to check if a matching-depth/duration transit occurred in another year — if found at `t_2`, compute allowed alias periods `P_k = |t_2 - t_1| / k` (`k = 1..N`) that do **not** conflict with observed out-of-transit data!
3. **Physical Period Lower Bound (`P_min`):** From TIC v8 / Gaia DR3 stellar density `rho_star` and observed `duration_h` (assuming circular orbit `b = 0`), compute `P_circ_est` and `P_min` (minimum period consistent with no 2nd transit in the discovery sector).
4. **Full Vetting:** Run `catalogs.cross_match` (without period filter, checking known TOI/CTOI/EBs at target and within 150"), `gaia_neb`, and **single-event TPF difference-image centroid** (in-transit cadences vs local OOT cadences in the discovery sector).
5. Save `docs/dossiers/TIC_<id>_ST/` with `vetting.json`, `dossier.md`, and `diagnostic_sheet.png` (showing full discovery sector, zoom-in transit + `batman` fit, SAP vs PDCSAP + `SAP_BKG`, TPF difference image, and Gaia 60" map).

---

## Implementation Plan (4 Clean PRs / Steps for Claude)

| Step | Scope | Key Files | Acceptance Criteria (`pytest` + Smoke Test) |
| :--- | :--- | :--- | :--- |
| **Step 1** | **Phase B.2 Per-Sector Consistency Gate** | `vetting/multisector.py`, `vetting/run_dossier.py`, `tests/test_vetting.py` | Unit tests pass; re-running `run_dossier` on `TIC 290078690` and `TIC 237330599` automatically flags single-sector artifact, while `WASP-46 b` (`TIC 231663901`) still gets `PASS`. |
| **Step 2** | **Single-Transit Detector + FLTI** | `pipeline/single_transit.py`, `pipeline/injection.py`, `tests/test_single_transit.py` | Offline synthetic tests pass: recovers injected `2,000 ppm`, `4 h` single transit; rejects gap-edge dips, 1-point spikes, asymmetric steps, and `SAP_BKG` spikes; `< 0.15 s/star`. |
| **Step 3** | **Fresh-Sector M/K Queue + v4 Worker** | `scripts/build_queue_v4.py`, `pipeline/preprocessing.py`, `pipeline/worker.py`, `.github/workflows/nightly_hunt.yml` | Builds 5,000+ fresh S80–S105 M/K dwarf queue; smoke test on 20 stars runs both BLS + Single-Transit cleanly in `< 2 min` with `TESS-SPOC` 200s FFI support. |
| **Step 4** | **Single-Transit Dossier Mode** | `vetting/run_dossier.py`, `vetting/pixel_centroid.py`, `tests/test_vetting.py` | CLI `python -m vetting.run_dossier <TIC> --single-transit --t0 ... --duration_h ...` produces full `dossier.md` + `diagnostic_sheet.png` on a known long-period TOI (e.g. `TOI-2180 b` or `TOI-4633 c`). |

---

## Non-Goals (Keep Scope Lean)
- Do **not** add PyTorch or deep learning to `requirements-worker.txt` (keep CI fast and dependency-light).
- Do **not** run full multi-sector stacking inside GitHub Actions yet (keep CI 1-sector-per-star for speed; do multi-sector verification locally in Phase B.2).
- Do **not** overwrite `data/tic_queue.txt`, `data/cursor.txt`, or `data/scan_log.csv` history.
