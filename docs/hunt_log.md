# Field Log — TESS Planet Hunter

A candid Sunday-by-Sunday log of what the nightly bot brought home: the real planets it rediscovered, the mysterious signals, the bugs, the moments I had no idea what I was looking at, and what needs to be improved next.

---

## Hunt #1 — 2026-11-29: First Sunday Harvest

### The Numbers
| Metric | Value |
|---|---|
| Stars scanned (`cursor.txt`) | **925** / 10,000 |
| Stellar flares logged (`data/flares.csv`) | **5,535** |
| Eclipsing binaries filtered (`data/eclipsing_binaries.csv`) | **47** |
| Candidates surviving BLS + physical vetoes | **62** |
| Candidates passing AstroNet1D (`>= 0.40`) | **19** |
| Human triage decisions | **6 Flagged** / **13 Rejected** |

---

### "We Found Planets… Wait, They Already Have Owners"

I had already made peace with NASA not letting me name a planet after myself — turns out my first three planets already had names too.

Running completely blind on the first 925 stars in the queue, the pipeline independently recovered **three confirmed Hot Jupiters** with near-exact orbital periods and radii:

| # | TIC ID | Confirmed Name | NASA Catalog | Our Pipeline | AI Score |
|---|---|---|---|---|---|
| #7 | `TIC 388104525` | **WASP-119 b** (`TOI-112.01`) | `P = 2.4998 d` | **`P = 2.500 d`** | `83.7%` |
| #10 | `TIC 231663901` | **WASP-46 b** (`TOI-101.01`, ~1,210 ly) | `P = 1.4304 d` | **`P = 1.430 d`**, `Rp = 0.93 R_Jup` | `75.6%` |
| #17 | `TIC 70440470` | **WASP-112 b** (`TOI-126.01`, ~1,467 ly) | `P = 3.035 d`, `1.19 R_Jup` | **`P = 3.035 d`**, **`Rp = 1.16 R_Jup`** | `60.0%` |

Even though these are known worlds, watching a zero-cost GitHub Actions pipeline + home-trained 16k-parameter CNN pull three real exoplanets out of raw NASA FITS files on its very first weekend is the best end-to-end validation I could have hoped for.

---

### The Unresolved Mystery: `TIC 150101472`

> **Update (2026-12):** Solved, not a planet. The Phase B pixel-level vetter found a 30.77" difference-image centroid shift (5.85σ) and a significant secondary eclipse (`sig_sec = 17.08`); the source is the known TESS eclipsing binary `TIC 150101476`, 31.27" away.

- **Candidate #18:** `P = 3.278 d` | Duration: `2.40 h` | Depth: `1,000 ppm` | `Rp = 0.43 R_Jup` (~Saturn-sized) | AI Score: `52.2%`
- Unlike the three WASP planets above, **`TIC 150101472` does not have an official TOI designation** (only flagged in citizen-science discussions like Planet Hunters TESS).
- The dip is clean and periodic, though slightly **V-shaped** — which often points to a grazing transit or a background eclipsing binary. Kept in `flagged_candidates.csv` for closer inspection on [ExoFOP-TESS](https://exofop.ipac.caltech.edu/tess/target.php?id=150101472).
- Also flagged two noisy-but-structured low-SNR dips (`TIC 31780697` and `TIC 141028120`) to revisit once the pipeline has better detrending.

---

### The Human Learning Curve (Honest Notes)

Going into this first Sunday, I genuinely didn't trust my own eyes to separate real transits from noise. A few very real moments from today:

1. **First-minute bug:** On candidate #1, pressing the Down Arrow to reject did nothing. Turned out to be a classic Python/Matplotlib garbage-collection trap — `CandidateTriage(target_npz)` wasn't assigned to a variable, so Python silently dropped the keyboard event listener before `plt.show()`. Fixed in one line (`triage = CandidateTriage(target_npz)`).
2. **Learning to read Global vs. Local views:** I generated a reference cheat sheet (`docs/triage_cheat_sheet.png`) and reviewed all 19 candidates side by side. The biggest "aha!" moment was **#19 (`TIC 232073492`)**: zoomed in, it looked like a deep transit, but the Global view revealed a smooth, continuous sine wave across the entire orbit — a textbook rotating spotted star (or contact binary), not a planet.
3. **Workflow upgrade:** Taking individual screenshots of 19 candidates got old fast, so I added `scripts/export_candidates_grid.py` to export 5 candidates per high-res contact sheet for rapid batch review.

---

### AI & Pipeline Lessons Learned (Roadmap for v2)

Today's failures were just as valuable as the 3 real planets — and right after Hunt #1, a deeper quantitative audit of all 62 raw candidates and all 925 scanned stars exposed several hard truths we didn't want to sweep under the rug:

#### Post-Mortem Audit: When a 2-Line Physics Filter Beat Our CNN

1. **BLS found the 3 planets — the CNN actually buried them:**
   - Out of 62 candidates that reached the CNN, **43 sat on the edges of the BLS duration grid** (`0.96 h` min or `4.8–5.28 h` max), many with short periods (`~0.5 d`) where a 5-hour dip covers 40% of the entire orbit — physically impossible for a planet.
   - Applying a simple 2-line physical filter (`duration / period < 0.10` + not on the duration grid edge) and sorting by **SDE** put **WASP-119 b, WASP-46 b, WASP-112 b, and `TIC 150101472` directly in the Top 4**. Our CNN ranked those same planets 7th, 10th, and 17th behind 6 pure-noise false positives.
   - *Root cause:* The CNN was trained only on NASA TOI `PC` vs. `FP` (real astrophysical signals: planets vs. eclipsing binaries). It had **never seen a BLS noise peak** during training, and it learned a shortcut ("small `Rp` = planet") that noise easily mimics.
2. **Training–serving skew & systematic depth crushing (`-28%` to `-63%`):**
   - `flatten(window_length=501)` didn't just leave small shoulders — it **crushed measured transit depths by 28% to 63%** compared to NASA catalog values (`WASP-46 b`: `10,938` vs. `18,961 ppm`; `WASP-119 b`: `5,337` vs. `14,621 ppm`; `WASP-112 b`: `11,724` vs. `16,196 ppm`). Even our seemingly close `WASP-112 b` radius (`1.16` vs. `1.19 R_Jup`) was partly a lucky cancellation with stellar radius.
   - Meanwhile, `prepare_data.py` trained on clean catalog ephemerides, catalog `pl_rade`, brightest stars (`ORDER BY st_tmag ASC`), and no flare masking — a completely different distribution from `worker.py`.
3. **Unmeasured recall (`3 / 5` known TOIs in range):**
   - Cross-matching the 925 scanned stars against the NASA TOI catalog showed **5 detectable TOIs within `P <= 11 d`**. We caught 3 (the 3 deepest Hot Jupiters) and missed 2: `TOI-407.01` (`4,990 ppm`, rejected at the borderline `odd-even Z = 3.41` vs. `3.0` threshold) and `TOI-7682.01` (`755 ppm`, vanished silently because `worker.py` doesn't log per-star outcomes or download failures).
4. **Inflated byproduct catalogs:**
   - The 5,535 logged flares came from just **91 stars** (up to 657 "flares" in a single 27-day sector) because `N1=N2=N3=3` was too loose on pulsating/noisy stars — risking over-masking real transits.
   - Several of the 47 "eclipsing binaries" were actually noise on giant stars or high-duty-cycle vetoes, so `eclipsing_binaries.csv` is more accurately a log of **vetoed signals**.

#### v2 (Phase 1) Implemented & Benchmarked — Same Day

Instead of waiting a week, we shipped Phase 1 immediately and re-tested on the exact same targets:

- **What changed:** Duty-cycle constraint (`duration / period < 0.10`) baked directly into the BLS search loop, 5,000-step log-uniform period grid + 16-step log duration grid, grid-edge veto, two-pass transit-masked detrending (`±1.5 × duration`), tighter flare thresholds (`N1=4, N2=4, N3=5`) + 10% max masked-fraction guard, per-star `data/scan_log.csv`, a 35-minute runtime budget (which also explained why Nov 27 had no commit — it hit the 45-min CI timeout!), plus `scripts/check_known_targets.py` and `tests/test_injection.py`.
- **Depth accuracy fixed:**

| Target | NASA Catalog | v1 Pipeline | v2 Pipeline | Status |
|---|---|---|---|---|
| **WASP-46 b** | `18,961 ppm` | `10,938 ppm` (`-42%`) | **`17,927 ppm` (`-5%`)**, SDE `18.5` | ✅ |
| **WASP-119 b** | `14,621 ppm` | `5,337 ppm` (`-63%`) | **`13,403 ppm` (`-8%`)**, SDE `13.9` | ✅ |
| **WASP-112 b** | `16,196 ppm` | `11,724 ppm` (`-28%`) | **`15,433 ppm` (`-5%`)**, SDE `12.9` | ✅ |
| **TOI-407.01 (APC)** | `4,990 ppm` | EB veto (`Z=3.41`) | Candidate, `8,171 ppm` (`+64%`) | ⚠️ Long-transit mask over-interpolation |
| **TOI-7682.01** | `755 ppm` | Silent drop | Signal absent in this sector (`SDE 1.6` at true period); v2 picked up a false noise peak at `P = 6.59 d` (now observable in `scan_log`) | ❌ |

- **False-alarm drop (in-sample vs. out-of-sample):** On the original 62 Hunt #1 candidates, v2 shrank the list to **12** while keeping all 3 WASP planets and `TIC 150101472` (whose un-crushed depth jumped from `1,000` to **`1,764 ppm`**), eliminating 12 of the 13 human-rejected false alarms — though because those rules were designed after seeing Hunt #1, that number is only an in-sample sanity check. On a cleaner **out-of-sample test of 80 fresh unseen stars**, candidate volume dropped from **5** (all `P < 1 d` artifacts) to **3** (with remaining false alarms now concentrated in short-duration `SDE 7–8` peaks).
- **Decision for Phase 2 (No AI for AI's sake):** Rather than burning 12 hours locally downloading 6,000 noise stars, we will switch Sunday triage to **SDE-first ranking** (with v2's ~3–4% candidate rate, weekly review stays tiny) and let the nightly GitHub Actions runs naturally accumulate clean v2 negatives in `scan_log.csv` + `triage_logs/` before training and benchmarking CNN v2 against SDE.

---

### First Live v2 Cloud Run — 2026-11-29 (Observability Pays Off on Day 1)

Right after pushing v2, we triggered a live GitHub Actions run (`cursor`: `925 → 1,225`) and inspected the very first `data/scan_log.csv`:

- **What worked in production:**
  - `AltaiPony` ran cleanly in CI (zero `no_altaipony` fallbacks) and logged only **21 flares** instead of thousands of false spikes.
  - The 10% flare-mask guard triggered on **TX Reticuli** (`TIC 38587180`), skipping 287 false flare triggers that would have wiped out **52%** of the light curve.
  - Only **3 candidates** came out of the 100 successfully queried stars (`batch_20261129_0956.npz`), all 3 triaged and logged cleanly as our first v2 negatives.
  - Funny bonus for our CNN: while SDE ranked two fast-pulsating stars #1 and #3 (`SDE 10.72` and `7.46`), our existing CNN scored them **`4.9%`** and **`2.8%`** — it recognized sine-wave pulsators instantly.
- **Hidden bug caught immediately by `scan_log.csv`:**
  - Stars `#1–#200` (MAST chunks 0 and 1) **all** returned `no_spoc_url` (`200/300` lost!), while stars `#201–#300` (chunk 2) succeeded `100/100`.
  - *Root cause:* `fetch_spoc_urls(..., chunk_size=100)` with `Observations.TIMEOUT = 30` was timing out on 100-star MAST queries and silently dropping entire chunks. Without `scan_log.csv`, we would have been throwing away two-thirds of every nightly run without ever knowing.
  - *Fix shipped immediately:* Reduced `chunk_size` to `25`, raised `TIMEOUT` to `60s`, and added 3-attempt retry with backoff in `pipeline/preprocessing.py`.

---

## Cosmic Curiosities — Weird Stars Found Along the Way

Not every interesting signal is a planet — half the fun of scanning raw space-telescope data is stumbling across strange stars in the wild:

| TIC ID | Common Name | What It Actually Is | How It Showed Up in Our Pipeline |
|---|---|---|---|
| `TIC 38587180` | **TX Reticuli** | Fast-pulsating $\delta$ Scuti / $\gamma$ Doradus star ("breathing" every ~2.5 h) | Triggered 287 false flares (`52%` of data — caught by our v2 mask guard!); BLS latched onto its 5× harmonic (`P = 0.519 d`), producing 5 crisp sine waves in the Global view (`CNN: 2.8%`). |
| `TIC 350764481` | — | Fast rhythmic pulsator ("breathing" every ~3.65 h) | Top SDE hit of the first v2 run (`SDE 10.72`, `9,900 ppm`), folded into 5 textbook sine waves at its 5× harmonic (`P = 0.762 d`, `CNN: 4.9%`). |
| `TIC 232073492` | — | Rotating heavily spotted star / contact binary | Looked like a deep dip zoomed in (`5,266 ppm`), until the Global view revealed one smooth continuous sine wave across the entire `0.597 d` orbit. |
| `TIC 167754523` | **TOI-409.01** | Cataloged background eclipsing binary (EB) | Resurfaced as a noisy `183 ppm` dip in v2's first live run. |

---

*Next Sunday target: verify full 300/300 MAST fetch rate after the chunk-size fix, check `TIC 150101472` (`1,764 ppm`) on ExoFOP-TESS, and keep growing our v2 field dataset.*
