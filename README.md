# TESS Planet Hunter

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1D%20CNN-EE4C2C?logo=pytorch&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-Nightly-2088FF?logo=githubactions&logoColor=white)
![NASA TESS](https://img.shields.io/badge/Data-NASA%20TESS-0B3D91)

**Part I of the Sunday Hunter Trilogy** — the project that started my zero-cost nightly GitHub Actions + 15-minute Sunday triage obsession.

I built **TESS Planet Hunter** after reading [Pavel Rabtsevich's story](https://www.reddit.com/r/ClaudeAI/comments/1wzw8zd/i_think_i_found_a_planet_nobody_knew_existed_i/) about hunting an undiscovered exoplanet in open NASA satellite data and getting hooked on the idea. At first I genuinely thought that if I found one, I'd get to name it after myself — turns out NASA and the IAU don't let you do that. I almost dropped the whole idea right there, but honestly, the thought of finding a real planet from my laptop was still way too cool to pass up.

I didn't want a project that needed babysitting all week, so I decided to automate the search and only spend a quiet 15 minutes on Sunday reviewing results. There was just one catch: I quickly realized that finding planets means reading hundreds of noisy star-brightness graphs — and I had no idea how to read a light curve yet. Instead of giving up or eyeballing raw noise, I automated *that* part too: a nightly GitHub Actions pipeline cleans and pre-filters ~230–300 NASA TESS stars a day, physics-based signal ranking (backed by a lightweight PyTorch 1D CNN second opinion) surfaces the strongest planet-like dips, and a keyboard-driven dark-mode UI lets me review the top candidates in 15 minutes every Sunday.

### The Sunday Hunter Trilogy

| Part | Project | What It Hunts | Open Data |
| :---: | :--- | :--- | :--- |
| **I** | **TESS Planet Hunter** *(this repo)* | Undiscovered exoplanets | NASA TESS |
| **II** | [Subsurface Ghost Hunter](https://github.com/CemreMetin/subsurface-ghost-hunter) | Buried Roman foundations in Niğde | ESA Sentinel-2 |
| **III** | [ZTF Shadow & Blindspot Hunter](https://github.com/CemreMetin/ztf-shadow-hunter) | Suddenly dimming stars & AI blind spots | ZTF / ALeRCE |

### My Twist on the Idea
- **Zero-cost cloud autopilot:** Rather than running manual scans on my laptop, a stateless GitHub Actions job runs every night at 03:00 UTC and saves tiny compressed `.npz` vectors back to the repo.
- **Flare-first cleaning & bonus datasets:** Stellar flares are detected and masked *before* the transit search so they don't drown out planet signals — and both flares (`flares.csv`) and eclipsing binaries (`eclipsing_binaries.csv`) are saved as byproducts instead of discarded.
- **Physics-first ranking, 1D CNN second opinion & keyboard triage:** Instead of manually inspecting raw plots, survivors are ranked by transit signal strength (SDE), scored by a compact PyTorch 1D CNN trained on 500 labeled NASA TOI stars as a second opinion, and reviewed in a fast dark-mode keyboard UI.

---

## What It Looks For

Every night, the pipeline downloads brightness recordings (light curves) of ~230–300 stars observed by NASA's TESS space telescope and catches three things:

1. **Exoplanet Candidates (Main Target):** When a planet crosses in front of its star, the star's light dips slightly at regular intervals, forming a clean, flat-bottomed **U-shaped** dip. These are saved as compact `.npz` files under `pending_candidates/`.
2. **Stellar Flares (Byproduct):** Sudden magnetic explosions on stars that spike in seconds and fade over hours. I detect and cut these out *first* (using `AltaiPony`) so they don't ruin the planet search, and log them to `data/flares.csv`.
3. **Eclipsing Binaries (Byproduct):** Pairs of stars orbiting and eclipsing each other. They look like planets at first glance, get caught by my analytical veto checks, and are logged to `data/eclipsing_binaries.csv`.

---

## How It Works

Saving raw NASA FITS files in Git would blow up the repo in days, and feeding noisy raw light curves straight into a neural network produces too many false alarms. So I split the system into **three simple stages**:

```mermaid
flowchart TD
    A[TESS Star Queue<br/>v4: data/tic_queue_v4.csv] --> B[Nightly GitHub Actions<br/>~230-300 Stars / Night]
    B --> C[Remove Stellar Flares<br/>AltaiPony -> flares.csv]
    C --> D[Search Periodic Dips<br/>Box Least Squares + Veto Checks]
    D -->|Binary Stars| E[data/eclipsing_binaries.csv]
    D -->|Planet Candidates| F[Tiny Compressed Vectors<br/>pending_candidates/batch_*.npz]
    F --> G[Sunday Local Ranking & Scoring<br/>SDE Ranking + PyTorch 1D CNN]
    G --> H[Keyboard Triage UI<br/>Right: Verify · Down: Reject · Up: Flag]
```

- **Stage 1 — Nightly Cloud Filter (Automated):** Every night GitHub Actions picks up where it left off in the star queue (`data/cursor_v4.txt` in v4), downloads one TESS sector for each of the next ~230–300 stars, cuts out flares, and searches for repeating dips. Every star's outcome goes into `data/scan_log_v4.csv` (v3 history stays frozen in `data/scan_log.csv`), and only the few-kilobyte vectors of the survivors are committed back, never the raw FITS files. *Under the hood: scheduled for 03:00 UTC (GitHub's queue usually starts it later) with a 35-minute budget; flares masked up to 10% of the curve; Box Least Squares limited to `P <= 11 d` and `duration / P < 0.10`; two-pass transit-masked detrending.*
- **Stage 2 — Ranking & Local 1D CNN (`AstroNet1D`):** Candidates are ranked by signal strength (**SDE**) by default. My small PyTorch CNN scores each one too, but for now its score is shown only as a second opinion, until it earns its place back (see the v1 model notes below).
- **Stage 3 — Sunday Keyboard Review (`triage.py`):** A fast dark-mode window shows unreviewed candidates one by one with both SDE and AI score. `Right` verifies, `Down` rejects (or `1`–`5` to tag a quick reason), `Up` flags for ExoFOP-TESS follow-up, and `Left` undoes if I hit the wrong key.

**What changed in v4:** v1–v3 scanned the 2018 Sector 1 SPOC 2-min stars, the most mined data in TESS history, so new candidates were rare. v4 scans 200 s TESS-SPOC FFI light curves of M/K dwarfs from Sectors 85–86, adds a single-transit search (Track B, `pipeline/single_transit.py`) for long-period planets that BLS cannot fold, and sends survivors to a local multi-sector vetter (Phase B: centroids, Gaia neighbors, per-sector depths, LEO-Vetter) that builds a dossier per candidate. Design notes: [docs/v3_blueprint.md](docs/v3_blueprint.md), [docs/v4_blueprint.md](docs/v4_blueprint.md).

---

## The v1 Model, Briefly

The v1 CNN reached a test ROC-AUC of `0.785` and `81.5%` precision on bright NASA TOI stars, then dropped to about `16%` precision on real field data, where it had never seen BLS noise peaks. Since then candidates are ranked by SDE and the CNN score is only a second opinion; the full story and the bugs are in [docs/hunt_log.md](docs/hunt_log.md).

---

## Results

### Blind recovery of known planets
- **Blind scan (v1–v3, 3,295 Sector 1 stars):** recovered 4 confirmed hot Jupiters (`WASP-46 b`, `WASP-111 b`, `WASP-112 b`, `WASP-119 b`) and 1 NASA sub-Neptune candidate (`TOI-4315.01`). "Recovered" means the pipeline found them without being told where to look; they were already known.
- **Positive control (v4, not blind):** `TOI-1899 b` was run on purpose to test the single-transit search. Its S81 and S82 transits (200 s FFI) were recovered within 0.005 d of the predicted times; an S75 transit next to a data gap is excluded by design.

### A v1 mystery, closed: `TIC 150101472`
Hunt #1's "unresolved" non-TOI candidate turned out not to be a planet. The Phase B vetter measured a 30.77" difference-image centroid shift (5.85σ) and a significant secondary eclipse (`sig_sec = 17.08`). The dips come from `TIC 150101476`, a known TESS eclipsing binary 31.27" away. Killing your own best candidate is less fun than finding a planet, but it is most of the job.

### A blind-recovered candidate: `TIC 65575657`
Found by v4 (2,800 of 6,667 M/K dwarfs scanned so far), then audited by hand. It is a **candidate**, not a validated planet, and not a new discovery: the independent search [eumemic/exoplanets](https://github.com/eumemic/exoplanets) had already listed the signal on 2026-10-09 (also credited there: F. Molina, [Zenodo 23644746](https://doi.org/10.5281/zenodo.23644746), 2026-10-25). We found those listings on 2026-12-15, after our own blind detection.

| Parameter | Value |
|---|---|
| Period | `5.1878696 ± 0.0000096 d` |
| T0 | `2460648.86799 ± 0.00126 BJD_TDB` |
| Depth | `2141 +109/−101 ppm` |
| Duration (T14) | `2.49 ± 0.07 h` |
| Radius | `3.67 ± 0.40 R⊕` (a sub-Neptune) |
| Transits used | 6 (S18 + S86). 7 fall in usable data; one S18 event is excluded because it sits next to a data gap with a centroid excursion ~25× larger than the others |
| Independent check | all 6 transits also visible in the independent QLP light curves |
| TRICERATOPS | `FPP = 0.028 ± 0.003`, `NFPP = 0.0088` → **unclassified** under Giacalone et al. (2021): both "validated" (FPP < 0.015) and "likely planet" (FPP < 0.5) also need NFPP < 0.001 |
| Known caveat | Gaia `RUWE = 1.25`: an unresolved companion closer than ~2" is not excluded; needs high-resolution imaging |
| Catalogs | 0 TOI / CTOI within 3' as of 2026-12-09 |

ExoFOP status: vetting summary posted as an Observing Note (tag `20261210_karademir_vetting_1`); not a TOI or CTOI. Full audit (per-transit depths, centroid tests, neighbor astrometry, open items): [docs/results/TIC_65575657_audit.md](docs/results/TIC_65575657_audit.md).

### Cosmic curiosity: `TIC 21099038`
The single-transit search found a clean, symmetric `−11,000 ppm` dip in S85 with no centroid shift. The TESSCut 11×11 difference image showed why: a bright point source appeared in empty sky inside the SPOC background annulus, the background got over-subtracted, and the star appeared to dim. Most likely a Solar System asteroid passing through. I went looking for planets and caught a rock photobombing the background.

---

## Want to Run It Yourself?

You can fork this repo and run your own nightly planet hunt in about 20 minutes:

### 1. Set up your local environment
```bash
git clone https://github.com/CemreMetin/tess-planet-hunter.git
cd tess-planet-hunter

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Build your star queue & train the model (one-time setup)
> These steps set up the v1–v3 pipeline. The nightly job now runs v4 (`QUEUE: v4`), whose queue comes from `python scripts/build_queue_v4.py`.

```bash
# Pull 10,000 real TESS SPOC star IDs from MAST
python scripts/build_queue.py --count 10000

# Download 500 labeled NASA TOI light curves (~15 min)
python -m ai.prepare_data --limit 250

# Train, evaluate on unseen test stars, and plot ROC/PR curves
python -m ai.train
python -m ai.evaluate
python -m ai.curves
```

### 3. Turn on the nightly automation
In your GitHub repo:
1. Go to **Settings → Actions → General → Workflow permissions** and enable **Read and write permissions**.
2. Go to **Actions → Nightly TESS Hunter → Run workflow** to test your first cloud run.

### 4. Your weekly Sunday routine (~15 min)
```bash
git pull
python -m ai.predict
python triage.py
```

---

## Project Layout

```text
.
├── .github/workflows/nightly_hunt.yml   # Nightly 03:00 UTC GitHub Actions job
├── pipeline/
│   ├── preprocessing.py                 # Fast batch MAST downloader & view binning
│   ├── vetos.py                         # Odd-even, radius & secondary eclipse filters
│   ├── injection.py                     # Flux-level transit injection completeness checks
│   ├── single_transit.py                # v4 Track B: single-transit (long-period) search
│   └── worker.py                        # Nightly scanner (AltaiPony + BLS)
├── ai/
│   ├── prepare_data.py                  # NASA TOI training dataset builder
│   ├── augmentation.py                  # Light curve data augmentation
│   ├── model.py                         # Compact PyTorch 1D CNN (AstroNet1D)
│   ├── train.py                         # Train/val/test trainer + scaler export
│   ├── evaluate.py                      # Unseen test evaluation & confusion matrix
│   ├── curves.py                        # ROC & Precision-Recall curve plots
│   └── predict.py                       # Ranks & scores nightly batches for triage
├── vetting/                             # Deeper single-candidate checks (centroid, Gaia neighbors, multi-sector) -> dossier
├── scripts/
│   ├── build_queue.py                   # v1–v3 queue: data/tic_queue.txt from MAST
│   ├── build_queue_v4.py                # v4 queue: TESS-SPOC FFI M/K dwarfs -> data/tic_queue_v4.csv
│   ├── check_known_targets.py           # Re-runs the worker on known planets (regression / recall check)
│   ├── export_candidates_grid.py        # Exports a contact-sheet grid figure of candidates
│   └── make_cheat_sheet.py              # Generates docs/triage_cheat_sheet.png
├── docs/
│   ├── hunt_log.md                      # Sunday-by-Sunday field log
│   ├── v3_blueprint.md, v4_blueprint.md # Design notes for each pipeline version
│   └── results/                         # Public candidate audits (TIC 65575657)
├── tests/                               # Offline tests (injection, vetting, predict)
├── triage.py                            # Dark-mode keyboard candidate reviewer
├── requirements.txt                     # Local environment (PyTorch + Astronomy)
├── requirements-worker.txt              # Lightweight CI environment (no PyTorch)
├── requirements-vet.txt                 # Local Phase B vetter environment
└── CITATION.cff                         # How to cite this repo
```

---

## Credits
- Satellite data from the **NASA TESS Mission** via **MAST** and the **NASA Exoplanet Archive**.
- 1D CNN architecture inspired by **AstroNet** (Shallue & Vanderburg, 2018).
- Part of the code was written with AI coding assistants; the research questions, data vetting, interpretations, and mistakes are mine.
- Cemre Metin Karademir · [cemremetin.xyz](https://cemremetin.xyz) · ORCID [0009-0009-1407-9980](https://orcid.org/0009-0009-1407-9980)
