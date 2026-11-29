# TESS Planet Hunter — Pipeline v3 & CTOI Blueprint (Rev 2 — Signed Off)

> **Mission ceiling (Decision 1A):** Independent discovery and **NASA ExoFOP-TESS Community TOI (CTOI)**–grade vetting on 2-minute SPOC light curves, built for zero-cost nightly cloud scanning + 15-minute Sunday local triage.
>
> **Status:** Technically signed off after dual-model architecture review. Implementation proceeds in controlled single-variable increments: **Phase A.1 → Phase A.2 → Phase B → Phase C (gated)**.

---

## 0. Scientific Ceiling & CTOI Evidence Standard

Every novel candidate surviving Sunday vetting should produce a **CTOI- and publication-ready evidence packet** containing:
1. All four ephemeris/transit parameters **with measured uncertainties** (`P ± σ`, `T0 ± σ` in BJD/BTJD, `depth ± σ` in ppm, `T14 ± σ` in hours) — all strictly `> 0`.
2. A phase-folded light curve with the fitted transit model.
3. Bidirectional harmonic-aware cross-match proof (`P/5…P/2` and `2P…5P`) showing the signal is not a known TOI, CTOI, TCE, VSX variable, or cataloged EB.
4. Pixel-level centroid localization proof (TPF difference-image centroiding) + Gaia DR3 astrometry (`RUWE`, `ipd_frac_multi_peak`) and neighbor NEB clearance table.
5. End-to-end Flux-Level Transit Injection (FLTI) completeness calibration.

> **Verification gate before Phase B:** Deep research flagged an August 19, 2026 ExoFOP policy requiring a peer-reviewed publication (e.g., *RNAAS* / *RASTI* / *JOSS*) prior to CTOI submission and TFOP WG Policy v21 co-authorship terms. Verify the live ExoFOP CTOI submission page directly before finalizing Phase B dossier export templates. Phase A does not depend on this policy.

---

## 1. System Architecture: Two-Environment Split

To keep nightly cloud runs fast and unbreakable, v3 separates **discovery** from **deep vetting**:

* **Cloud Worker (`requirements-worker.txt`, GitHub Actions Ubuntu Python 3.10):**
  * Lean, pinned dependencies (`wotan==2.1.1` in A.2, `batman-package==2.5.3` in A.1 — verified cp310 manylinux wheels compatible with `numpy<=2.2.6` and `AltaiPony`).
  * Deterministic single-sector scanning + 5% FLTI completeness logging (`~190–230` real stars/night within 35-min budget; ~50 nights for the 10k queue).
* **Local Sunday Vetter (`requirements-vet.txt`, isolated Windows Python 3.12 venv):**
  * `leo-vetter==1.2.0`, `exovetter==0.0.16` (+ `lpproj` only; avoid `[all]` extra), `transit-diffImage` pinned to a specific Git commit hash (`git+https://...@<commit>`), `batman-package==2.5.3`, `wotan==2.1.1`, `astroquery`.
  * **Isolation rule:** Vetter code must **never** import `pipeline.worker` (which pulls `AltaiPony`, broken on NumPy >= 2.4 locally); importing `pipeline.preprocessing` is safe.
* **Explicitly Excluded / Parked:** ZTF/ASAS-SN chromatic tests (southern Sector 1 queue outside ZTF, SPOC targets saturate), 2MASS/WISE SED (already in TIC v8), VESPA (retired 2023), 1D CNN / ExoMiner-lite from scratch, automated TRICERATOPS (manual only for rare `< 8 R_Earth` finalists, 10-run ensemble), separate Cosmic Curiosities DB (`status=veto_pulsator` in `scan_log.csv` is sufficient).

---

## 2. Phase A — `v3-worker` (Split Into Two Single-Variable Releases)

Phase A is deliberately split into **A.1** and **A.2** so FLTI measures the v2 baseline *before* detrending and FA vetoes change.

### Phase A.1 — Baseline Instrumentation, Quality, Pulsator Veto & FLTI (Now)
**Dependency change:** Pin `batman-package==2.5.3` in `requirements-worker.txt` (verify `import batman` on CI Python 3.10 / NumPy 2.2). Keep `PIPELINE_VERSION = "v2"` (detrending views unchanged).

1. **Strict Quality Masking (`pipeline/preprocessing.py`):**
   * Apply `QUALITY == 0` (or `lightkurve` `quality_bitmask="hard"` equivalent) alongside finite `time`, `flux`, `flux_err > 0` to drop momentum dumps (bit 6) and scattered light (bit 13).
   * Keep `time` and `t0` strictly `float64`.
2. **Zero-Cost `has_spoc_dv` Flag (`pipeline/preprocessing.py` & `pipeline/worker.py`):**
   * `fetch_spoc_urls` already sees `_dvt.fits` / `_dvr.xml` rows in the MAST response; record a boolean `has_spoc_dv` column in `scan_log.csv` (and `batch_*.npz`) at zero extra API cost.
3. **SWEET / Lomb-Scargle Pulsator Veto (`pipeline/vetos.py`):**
   * Pure NumPy/SciPy: fit sinusoids at `P`, `P/2`, `2P` and check dominant Lomb-Scargle peak against `P/k` (`k = 1..5`).
   * Reject as `status = veto_pulsator` when sinusoidal amplitude is comparable to transit depth and exceeds calibrated SNR; log `ls_period` and `sweet_snr` in `reason`.
   * **Anti-circularity acceptance test:** Validate not only on `TX Reticuli` and `TIC 350764481`, but also on an independent out-of-sample test set of **>= 5 VSX fast pulsators** (and confirm 0 false rejections on the 3 WASP planets + `TOI-407` + `TIC 150101472`).
4. **Isolated 5% FLTI Injection-Recovery (`pipeline/injection.py` → `data/injection_log.csv`):**
   * **Selection:** Deterministic `int(tic) % 20 == 0` (~5% of stars; stratification by `Tmag`, `R*`, `noise_ppm` happens offline during analysis using logged metadata).
   * **Amortized I/O:** Run **3–4 independent injections** per selected star while the light curve is already in memory (~40–50 injections/night, ~5–6 min budget). Stop injections early if remaining runtime `< 5 min`.
   * **Physical injection:** Multiplicative `batman` Mandel-Agol quadratic model injected onto the **raw, pre-detrending** `QUALITY == 0` light curve.
     * Limb darkening: 3 `Teff` bands using fixed Claret TESS quadratic coefficients (no external lookup table file).
     * Adaptive Kipping (2010) supersampling: `supersample_factor=5` when `2.0 / max(t12_min, 0.1) > 0.20` else `1`, evaluated only in `|phase| < 1.5 * T14`.
     * Sampling: log-uniform `P ∈ [0.5, 11.0]` d (`N_tr >= 2`), log-uniform `Rp/R* ∈ [0.01, 0.20]`, uniform `b ∈ [0, 1]`, uniform `t0`, `e = 0`.
   * **Strict Isolation (Critical):**
     * Call `analyze_lightcurve(injected_lc, tic_str, flares_csv=None)` — NEVER write to `flares.csv`, `scan_log.csv`, `eclipsing_binaries.csv`, `batch_*.npz`, or `status_counts`.
   * **Separate Detection vs. Vetting Logging (`data/injection_log.csv`):**
     * Match rule: `|p_rec / p_inj - 1| < 0.01` (fundamental `1x`) or within `1%` of `2x, 0.5x, 3x, 0.33x` (harmonic), plus wrapped `dt0 < min(0.5 * dur_inj, 0.05 * p_inj)`.
     * Log **two distinct booleans**:
       * `detected_bls` (`sde >= 7.0` and fundamental ephemeris match — measures raw search recall)
       * `passed_vetos` (`detected_bls` AND `status == "candidate"` — measures end-to-end recall including veto cost)
     * Plus `recovered_harmonic`, `tmag`, `r_star`, `noise_ppm`, `sector`, `pipeline_version`, `veto_status`, `veto_reason`.

### Phase A.2 — Biweight Detrending, Dynamic Pass-2 & LEO FA Vetoes (After >= 2 Clean A.1 Nights)
**Dependency & Version Change:**
* Pin `wotan==2.1.1` in `requirements-worker.txt`.
* Bump `PIPELINE_VERSION = "v3"` in `pipeline/worker.py` AND update `ai/predict.py` to accept `{"v2", "v3"}` (so v3 batches are never silently skipped!) and propagate `has_spoc_dv` into `scored_*.npz`.

1. **Time-Windowed Biweight Detrending (`wotan`):**
   * Pass 1 (blind): `wotan.flatten(..., method="biweight", window_length=0.75, break_tolerance=0.5, edge_cutoff=0.25, cval=5.0)`.
   * Pass 2 (transit-masked, `±1.5 × dur_best` = `3 × dur_best` mask): dynamic window **`window_length = max(0.75, 6.0 * dur_best)`** (at least `2×` mask width so the window always contains unmasked baseline on both sides of transit center; if `wotan` lacks native mask support for biweight, detrend unmasked points and linearly interpolate `trend` across masked transits via `np.interp`).
2. **Lightweight LEO-Vetter FA Vetoes (Added & Measured Against A.1 FLTI Baseline):**
   * `per_transit_count >= 2` (log flag if `< 3`).
   * Gap proximity: veto (`veto_gap`) if `>= 50%` of transits fall within `2 * T14` of a `>= 0.3` d gap.
   * Per-transit depth array metrics (zero new models): `DMM > 1.5` (`veto_dmm`) + single-transit dominance ratio.
   * `SHP = F_max / (F_max - F_min) > 0.6` (`veto_shp`).
   * Align `Rp` upper bound to `22 R_Earth` (`~1.96 R_Jup`).
3. **A.2 Acceptance Gate:** Compare A.2 FLTI (`detected_bls` & `passed_vetos`) directly against A.1 baseline on `check_known_targets.py` + `injection_log.csv` (`TOI-407` depth fixed without degrading shallow-transit recall).

---

## 3. Phase B — `v3-vetter` (Local Sunday CTOI Dossier Engine)

**Environment:** Isolated local venv with `requirements-vet.txt` (include `setuptools` on Python 3.12 because `batman-package==2.5.3` imports `distutils`). Never imports `pipeline.worker`.
**Entry point:** `python -m vetting.run_dossier <scored_npz_or_tic_id>` → `docs/dossiers/TIC_<id>/` (`dossier.md`, `vetting.json`, `diagnostic_sheet.png`).

1. **B1 — Bidirectional Harmonic Catalog Cross-Match (`vetting/catalogs.py`):**
   * Local cached CSVs (`data/catalog_cache/`): ExoFOP TOI (`output=pipe`), ExoFOP CTOI (`output=pipe`), TESS-EBs (Prša 2022 + Kostov 2025 10k EB).
   * Live cone search (explicit `QUERY_FAILED` on outage, never silent pass): VizieR `B/vsx/vsx` + Gaia DR3 NSS.
   * Check `TIC ID` + sky cone (`21"` / `150"`) + bidirectional harmonics (`P/5…P/2` and `2P…5P` within `1%`) + `has_spoc_dv` flag.
2. **B2 — Multi-Sector Stitching & Narrow Linear Refinement (`vetting/multisector.py`):**
   * Cap at `MAX_SECTORS = 8` (spread across observed years to avoid CVZ GB downloads).
   * `QUALITY == 0`, per-sector/orbit median normalization (`flux/med`, `err/med`), `wotan` biweight, `CROWDSAP` drift audit (`c < 0.80` or `|Δc| > 0.05` warning; never double-correct `PDCSAP_FLUX`).
   * Fine linear-grid narrow-window BLS around known `P0` (+ `2x`, `0.5x`) with inverse-variance weights.
3. **B3 — Flux Vetting & 4-Parameter Uncertainties (`vetting/flux_suite.py`):**
   * Run `LEO-Vetter` (provides `batman`/`lmfit` transit fit, `V = Rp/R* + b < 1.5`, `Rp <= 22 R_Earth`, `DMM`, `Chases`, `SHP`, `ModShift`, `SWEET`, odd-even depth + timing). Reuse its fitted parameters and uncertainties directly (`P ± σ, T0 ± σ, depth ± σ, T14 ± σ`); add bootstrap only if any uncertainty is missing.
   * Run `exovetter` `LPP <= 3` as independent morphological check.
4. **B4 — Gaia DR3 Astrometry & NEB Clearance Table (`vetting/gaia_neb.py`):**
   * Target `RUWE` (`>= 1.4` high / `>= 1.2` moderate, soft flag) + `ipd_frac_multi_peak` (`> 2` strict / `< 10` green) + Gaia DR3 NSS.
   * All neighbors within `21"` and `150"` vs SG1 threshold $\Delta m_{\text{SG1}} = -2.5\log_{10}(\delta_{\text{obs}}) + 0.5$ (`"Cleared — too faint"` above).
5. **B5 — Independent Pixel Centroid (`vetting/pixel_centroid.py`):**
   * Primary path: TPF difference-image centroid via pinned `transit-diffImage` (`prfFitQuality >= 0.3` reliability gate) with `exovetter` Centroid fallback. (SPOC DV XML parser parked — candidates with DV reports are already flagged by `has_spoc_dv` / B1.)

---

## 4. Phase C — `v3-ranker` (Deferred Until Real Data Gate Opens)

* **Strict Activation Gate:** `N >= 300–500` real triaged candidates with sub-labels AND `>= 40` real positives (`known_toi` + strong candidates) with consistent vetting features.
* **Honest expectation:** Because Phase B vetting features are only generated for candidates reaching Sunday vetting, this gate may remain closed until late in or after the 10,000-star queue — and that is completely acceptable. Until it opens, physical vetoes + SDE remain the primary ranker.
* **When activated:** Monotonic Shallow LightGBM + L2 Logistic Regression over 18 dimensionless vetting features, out-of-fold Platt Scaling (never isotonic at `N <= 500`) + prior-odds shift, `5×5` TIC-grouped Stratified Group K-Fold, Adversarial Validation (`ROC-AUC ~ 0.50–0.60`), activated only if paired stratified bootstrap **$\Delta$PR-AUC** 95% lower CI `> 0`.
