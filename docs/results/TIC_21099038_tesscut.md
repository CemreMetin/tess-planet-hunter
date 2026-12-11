# TIC 21099038: single-transit event is an asteroid in the background pixels

**Disposition:** asteroid (manual override in `scripts/disposition_v4.py`). Checked 2026-12-11.

**Event (v4 single-transit search):** S85, t_mid = 3619.111 BTJD, 1.5 h, ~6700 ppm, SES 10.2 (inverted 5.0). The automatic rules in `disposition_v4.py` left it as `pc`: no gap within 45 h, centroid shift 0.7σ, no repeat in S18 or S58.

**Why it looked suspicious:** the dip sits at the end of a steep scattered-light drop in SAP_BKG (1200 → 1000 e⁻/s), and SAP_BKG shows a small shelf exactly during the event. The 1-D background rule (quadratic trend over 1–4 durations) cannot model that knee, so it did not fire.

**TESSCut check (S85, 11×11 cutout, target at pixel (5,5) as (col,row)):**

1. Per frame, subtract the cutout median (removes the common scattered-light term).
2. Per pixel, subtract a 3 h running median (keeps transients shorter than ~1 h per pixel).
3. Within ±0.5 d of t_mid, flag the brightest pixel at least 2.5 px from the target in each frame (> 8σ against the per-pixel scatter more than 2 durations from the event).

| t − t_mid (h) | Brightest off-star pixel (col,row) | Excess (σ) |
|---|---|---|
| −4.3 | (10,8) | 10.4 |
| −3.6 | (9,8) | 13.2 |
| −2.9 | (8,8) | 10.4 |
| −2.6 | (7,8) | 12.5 |
| −0.6 | (3,7) | 13.7 |
| +0.1 | (2,7) | 16.6 |
| +0.4 | (1,7) | 14.6 |
| +1.1 | (0,7) | 15.0 |

A point source moves monotonically from column 10 to column 0 along rows 8 → 7 in about 5.5 h (~1.8 px/h ≈ 38"/h, typical of a main-belt asteroid). Peak excess at mid-event: +20.8 e⁻/s in pixel (2,7), 3.6 px from the target. An earlier, separately run TESSCut 11×11 difference image reported the same object at this pixel (+14.2 e⁻/s, with a different background treatment).

**Mechanism:** the asteroid crosses the pixels used for the SPOC background estimate during the event. The background is over-estimated, so SAP (and PDCSAP) flux drops by the same amount; that is the shelf in SAP_BKG and the "transit" in the light curve. The target's own pixels are not dimmed.

**Rule note:** the automatic rules were not changed for this case. The asteroid rule needs a flux bump on the target's light curve; here the object never enters the target aperture, only the background pixels. A pixel-level moving-object check would catch it and is noted as a pipeline improvement.
