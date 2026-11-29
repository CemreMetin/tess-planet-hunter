# TESS Planet Hunter

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1D%20CNN-EE4C2C?logo=pytorch&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-Nightly-2088FF?logo=githubactions&logoColor=white)
![NASA TESS](https://img.shields.io/badge/Data-NASA%20TESS-0B3D91)

**Part I of the Sunday Hunter Trilogy** — the project that started my zero-cost nightly GitHub Actions + 15-minute Sunday triage obsession.

I built **TESS Planet Hunter** after reading [Pavel Rabtsevich's story](https://www.reddit.com/r/ClaudeAI/comments/1wzw8zd/i_think_i_found_a_planet_nobody_knew_existed_i/) about hunting an undiscovered exoplanet in open NASA satellite data and getting hooked on the idea. At first I genuinely thought that if I found one, I'd get to name it after myself — turns out NASA and the IAU don't let you do that. I almost dropped the whole idea right there, but honestly, the thought of finding a real planet from my laptop was still way too cool to pass up.

I didn't want a project that needed babysitting all week, so I decided to automate the search and only spend an hour or two on Sundays reviewing results. There was just one catch: I quickly realized that finding planets means reading hundreds of noisy star-brightness graphs — and I had no idea how to read a light curve yet. Instead of giving up or eyeballing raw noise, I automated *that* part too: a nightly GitHub Actions pipeline cleans and pre-filters 300 NASA TESS stars a day, a lightweight PyTorch 1D CNN scores the most planet-like dips, and a keyboard-driven dark-mode UI lets me review the top candidates in 15 minutes every Sunday.

### The Sunday Hunter Trilogy

| Part | Project | What It Hunts | Open Data |
| :---: | :--- | :--- | :--- |
| **I** | **TESS Planet Hunter** *(this repo)* | Undiscovered exoplanets | NASA TESS |
| **II** | [Subsurface Ghost Hunter](https://github.com/CemreMetin/subsurface-ghost-hunter) | Buried Roman foundations in Niğde | ESA Sentinel-2 |
| **III** | [ZTF Shadow & Blindspot Hunter](https://github.com/CemreMetin/ztf-shadow-hunter) | Suddenly dimming stars & AI blind spots | ZTF / ALeRCE |

### My Twist on the Idea
- **Zero-cost cloud autopilot:** Rather than running manual scans on my laptop, a stateless GitHub Actions job runs every night at 03:00 UTC and saves tiny compressed `.npz` vectors back to the repo.
- **Flare-first cleaning & bonus datasets:** Stellar flares are detected and masked *before* the transit search so they don't drown out planet signals — and both flares (`flares.csv`) and eclipsing binaries (`eclipsing_binaries.csv`) are saved as byproducts instead of discarded.
- **My own 1D CNN + keyboard triage:** Instead of manually inspecting raw plots, I trained a compact PyTorch 1D CNN on 500 labeled NASA TOI stars so my Sunday review only shows the cleanest, highest-scoring candidates.

---

## What It Looks For

Every night, the pipeline downloads brightness recordings (light curves) of 300 stars observed by NASA's TESS space telescope and catches three things:

1. **Exoplanet Candidates (Main Target):** When a planet crosses in front of its star, the star's light dips slightly at regular intervals, forming a clean, flat-bottomed **U-shaped** dip. These are saved as compact `.npz` files under `pending_candidates/`.
2. **Stellar Flares (Byproduct):** Sudden magnetic explosions on stars that spike in seconds and fade over hours. I detect and cut these out *first* (using `AltaiPony`) so they don't ruin the planet search, and log them to `data/flares.csv`.
3. **Eclipsing Binaries (Byproduct):** Pairs of stars orbiting and eclipsing each other. They look like planets at first glance, get caught by my analytical veto checks, and are logged to `data/eclipsing_binaries.csv`.

---

## How It Works

Saving raw NASA FITS files in Git would blow up the repo in days, and feeding noisy raw light curves straight into a neural network produces too many false alarms. So I split the system into **three simple stages**:

```mermaid
flowchart TD
    A[10,000 TESS Stars<br/>data/tic_queue.txt] --> B[Nightly GitHub Actions<br/>300 Stars / Night]
    B --> C[Remove Stellar Flares<br/>AltaiPony -> flares.csv]
    C --> D[Search Periodic Dips<br/>Box Least Squares + Veto Checks]
    D -->|Binary Stars| E[data/eclipsing_binaries.csv]
    D -->|Planet Candidates| F[Tiny Compressed Vectors<br/>pending_candidates/batch_*.npz]
    F --> G[Sunday Local AI Scoring<br/>PyTorch 1D CNN]
    G --> H[Keyboard Triage UI<br/>Right: Verify · Down: Reject · Up: Flag]
```

- **Stage 1 — Nightly Cloud Filter (Automated):** Scheduled nightly via GitHub Actions (cron `03:00 UTC`, typically executed later in the morning depending on GitHub's queue, within a 35-minute runtime budget covering ~230–300 stars/night). It picks up where it left off (`data/cursor.txt`), downloads one 2-minute SPOC sector per star in batches from MAST, masks flares (with a 10% max-mask guard), runs a duty-cycle-constrained Box Least Squares (BLS) search (`P <= 11 d`, `duration / P < 0.10`), applies two-pass transit-masked detrending, and logs every star's outcome to `data/scan_log.csv`. Only lightweight numeric vectors (`pipeline_version="v2"`, kilobytes, no raw FITS) are committed back to the repo.
- **Stage 2 — Ranking & Local 1D CNN (`AstroNet1D`):** Candidates are ranked by **SDE** by default (`--rank sde|cnn`) while a compact dual-branch PyTorch 1D CNN also scores each candidate (full orbit + zoomed dip + 6 physical scalars) for side-by-side reference and upcoming v2 benchmarking.
- **Stage 3 — Sunday Keyboard Review (`triage.py`):** A fast dark-mode window shows unreviewed v2 candidates one by one with both SDE and AI score. `Right` verifies, `Down` rejects, `Up` flags for ExoFOP-TESS follow-up, and `Left` undoes if I hit the wrong key.

---

## Model Results & Lessons Learned

I trained the model on **500 labeled NASA TESS stars** (`250` planet candidates, `250` false positives) pulled from the NASA Exoplanet Archive (`toi` catalog), using a strict **70% train / 15% validation / 15% test** split with feature scaling fit *only* on the training set.

| Metric (Unseen Test Set, n=75) | Result |
| :--- | :---: |
| Validation ROC-AUC | **0.836** |
| Test ROC-AUC | **0.785** |
| Test Precision (Planet Candidates) | **81.5%** |
| Avg. Score on Real Planets vs. False Alarms | **59.2% vs. 32.1%** |

> **Field reality check:** That `81.5%` offline precision was measured on bright NASA TOI catalog stars (`PC` vs. `FP`) and did **not** transfer to noisy field data (`~16%` in Hunt #1, since v1 never trained on BLS noise peaks). Because of that, **v2 ranks candidates by SDE by default** and keeps the CNN score as a reference until v2 field negatives accumulate for a fair retraining benchmark. Also note the scientific ceiling of the current design: scanning a **single TESS sector** per star is great for independent, zero-cost recovery and verification, whereas discovering brand-new faint planets NASA missed generally requires multi-sector stitching.

A few real bugs I hit and fixed along the way:
- **Flattening window trap:** Early on I used `window_length=101` for 2-minute TESS data — which is only ~3.3 hours! That accidentally smoothed away real 2–6 hour planet transits. Increasing it to `501` (~16.7 hours) immediately jumped my unseen test AUC from `0.67` to `0.785`.
- **Overfitting on small data:** My first CNN had ~140k parameters for a few hundred stars. Switching to a compact `16.4k`-parameter architecture with `AdaptiveAvgPool + AdaptiveMaxPool` closed the gap between validation and test scores.
- **Keeping CI fast & free:** GitHub Actions doesn't need PyTorch to scan stars, so I split dependencies into `requirements-worker.txt` (lightweight astronomy tools) and `requirements.txt` (full local ML setup).

---

## Field Log & First Real Recoveries

On **Hunt #1 (2026-11-29)** — after scanning the first **925 stars** — the pipeline independently recovered **3 confirmed exoplanets** blind: **WASP-119 b**, **WASP-46 b**, and **WASP-112 b**, plus an unresolved non-TOI candidate (**`TIC 150101472`**). A post-mortem audit right afterward revealed that our v1 CNN was actually losing to a 2-line physics filter and that unmasked detrending was crushing transit depths by 28–63%. **Pipeline v2** fixed both on the same day: depth errors on the three planets dropped to **5–8%**, and on a fresh out-of-sample test of **80 unseen stars**, false-alarm candidates dropped from **5 to 3** (with per-star outcomes now logged in `data/scan_log.csv`).

Read the full Sunday-by-Sunday story (wins, bugs, audits, and fixes) in [docs/hunt_log.md](docs/hunt_log.md).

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
│   └── worker.py                        # Nightly scanner (AltaiPony + BLS)
├── ai/
│   ├── prepare_data.py                  # NASA TOI training dataset builder
│   ├── augmentation.py                  # Light curve data augmentation
│   ├── model.py                         # Compact PyTorch 1D CNN (AstroNet1D)
│   ├── train.py                         # Train/val/test trainer + scaler export
│   ├── evaluate.py                      # Unseen test evaluation & confusion matrix
│   ├── curves.py                        # ROC & Precision-Recall curve plots
│   └── predict.py                       # Scores nightly batches for triage
├── scripts/
│   └── build_queue.py                   # Generates data/tic_queue.txt from MAST
├── triage.py                            # Dark-mode keyboard candidate reviewer
├── requirements.txt                     # Local environment (PyTorch + Astronomy)
└── requirements-worker.txt              # Lightweight CI environment (no PyTorch)
```

---

## Credits
- Satellite data from the **NASA TESS Mission** via **MAST** and the **NASA Exoplanet Archive**.
- 1D CNN architecture inspired by **AstroNet** (Shallue & Vanderburg, 2018).
- Built and iterated with AI pair-programming via **Google Antigravity**.
