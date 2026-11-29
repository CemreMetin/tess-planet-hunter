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

Today's failures were just as valuable as the 3 real planets:

1. **The CNN is overconfident on noisy candidates with "nice" scalars:**
   The top 6 highest-scored candidates (`84–94%`) were all low-SNR noise, while the 3 real Hot Jupiters scored `60–84%`. Because those noisy M-dwarf and solar-type stars had planet-like scalar numbers (`Rp ~ 0.1–0.2 R_Jup`, `P ~ 2–6 d`), the model leaned too heavily on the scalar branch and ignored how messy the light curves were.
   - *What saved us:* Keeping a **High-Recall threshold (`0.40`)**. If we had set a strict `0.85` cutoff, we would have missed **all three real planets** and `TIC 150101472`.
   - *Fix for v2:* Hard-negative mining — feed today's 13 rejected candidates (especially those `85–94%` false positives) back into the training set, and add an explicit **transit SNR / out-of-transit scatter** feature so the model can "feel" noise directly.
2. **Detrending distortion on very deep transits:**
   On deep `5,000–11,700 ppm` transits (`WASP-119 b`, `WASP-46 b`, `WASP-112 b`), `flatten(window_length=501)` slightly pulled up the baseline just outside ingress/egress (creating small "shoulders") and nudged the center of the transit floor slightly upward.
   - *Fix for v2:* Two-pass **transit-masked detrending** — mask out the BLS transit window before running `flatten()` so the filter never bends the dip itself.

---

*Next Sunday target: ~2,100+ additional stars scanned, ExoFOP check on `TIC 150101472`, and collecting enough labeled hard negatives to train AstroNet1D v2.*
