"""Bilinen hedefler uzerinde worker'i (log/dosya yazmadan) calistirir: regresyon ve recall kontrolu.

Kullanim: python -m scripts.check_known_targets 231663901 388104525 ...
"""
import sys
import time
import pandas as pd
from pipeline.preprocessing import fetch_spoc_urls, download_lightcurve_from_uri
from pipeline.worker import analyze_lightcurve, SCAN_LOG_COLUMNS, HAS_ALTAIPONY


def check_targets(tic_ids):
    url_map, dv_tics = fetch_spoc_urls(tic_ids)
    rows = []
    for tic in tic_ids:
        started = time.monotonic()
        uri = url_map.get(tic)
        if not uri:
            row = {"tic_id": tic, "status": "no_spoc_url"}
        else:
            try:
                row = analyze_lightcurve(download_lightcurve_from_uri(uri), tic, flares_csv=None)
                row["sector_file"] = uri.rsplit("/", 1)[-1]
            except Exception as e:
                row = {"tic_id": tic, "status": "error", "reason": f"{type(e).__name__}: {e}"[:200]}
        row["has_spoc_dv"] = tic in dv_tics
        row["sec"] = round(time.monotonic() - started, 1)
        rows.append({k: row.get(k) for k in SCAN_LOG_COLUMNS + ["sector_file", "sec"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(f"AltaiPony: {HAS_ALTAIPONY}")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70):
        print(check_targets(sys.argv[1:]).to_string(index=False))
