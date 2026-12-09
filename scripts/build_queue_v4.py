"""v4 kuyrugu: taze TESS-SPOC FFI (HLSP) sektorlerindeki M/K cuceler -> data/tic_queue_v4.csv

python -m scripts.build_queue_v4 --sectors 85-86
Yerelde bir kez calisir (sektor basina ~1 dk MAST + paralel TIC eslestirme); CI kuyruktaki data_uri'yi dogrudan indirir.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astroquery.mast import Catalogs

from pipeline.preprocessing import query_lc_products

QUEUE_PATH = os.path.join("data", "tic_queue_v4.csv")
CURSOR_PATH = os.path.join("data", "cursor_v4.txt")
CACHE = os.path.join("data", "catalog_cache")
TEFF_MAX, RAD_MAX, TMAG_MAX, CONTRATIO_MAX = 5200.0, 0.80, 13.5, 0.25
COLUMNS = ["tic_id", "sector", "data_uri", "exptime", "tmag", "teff", "rad", "logg", "contratio", "known"]


def sector_products(sectors):
    """TIC -> en son sektorun TESS-SPOC urunu (sektor, uri, exptime)."""
    best = {}
    for s in sectors:
        rows, _ = query_lc_products("TESS-SPOC", sequence_number=s)
        print(f"S{s}: {len(rows)} TESS-SPOC egrisi")
        for tic, seq, url, exp in rows:
            if tic not in best or seq > best[tic][0]:
                best[tic] = (seq, url, exp)
    return best


def _tic_batch(ids):
    c = Catalogs.query_criteria(catalog="Tic", ID=ids)
    cols = {"ID": "tic_id", "Tmag": "tmag", "Teff": "teff", "rad": "rad", "logg": "logg", "contratio": "contratio"}
    df = c[list(cols)].to_pandas().rename(columns=cols)
    df["tic_id"] = df["tic_id"].astype(str)
    return df


def tic_params(ids, batch=2000, workers=6):
    chunks = [ids[i : i + batch] for i in range(0, len(ids), batch)]
    out = []
    with ThreadPoolExecutor(workers) as ex:
        for k, df in enumerate(ex.map(_tic_batch, chunks), 1):
            out.append(df)
            if k % 10 == 0:
                print(f"  TIC {k}/{len(chunks)} parca")
    return pd.concat(out, ignore_index=True)


def known_tics():
    """TOI + CTOI + TESS EB katalogu (cache)."""
    known = set()
    for name, col in (("toi.csv", "TIC ID"), ("ctoi.csv", "TIC ID"), ("tess_ebs.csv", "TIC")):
        path = os.path.join(CACHE, name)
        if os.path.exists(path):
            known |= {str(x).strip().lstrip("0") for x in pd.read_csv(path, usecols=[col], dtype=str)[col].dropna()}
    return known


def select(meta, known, keep_controls=0.02, seed=42):
    """M/K cuce filtresi; bilinen nesneler atilir, keep_controls orani kor geri kazanim kontrolu olarak kalir."""
    num = {c: pd.to_numeric(meta[c], errors="coerce") for c in ("teff", "rad", "tmag", "contratio")}
    # rad <= 0.80 devleri zaten eler (lumclass gereksiz); NaN yaricap / Teff fiziksel olcu vermez
    ok = (num["teff"] <= TEFF_MAX) & (num["rad"] <= RAD_MAX) & (num["tmag"] <= TMAG_MAX) & ~(num["contratio"] > CONTRATIO_MAX)
    df = meta[ok.fillna(False)].copy()
    df["known"] = df["tic_id"].isin(known)
    rng = np.random.default_rng(seed)
    keep = ~df["known"] | (rng.random(len(df)) < keep_controls)
    return df[keep]


def build(sectors, keep_controls=0.02, reset_cursor=True):
    products = sector_products(sectors)
    ids = sorted(products)
    print(f"{len(ids)} benzersiz TIC, TIC v8 eslestiriliyor...")
    meta = select(tic_params(ids), known_tics(), keep_controls)
    meta["sector"] = [products[t][0] for t in meta["tic_id"]]
    meta["data_uri"] = [products[t][1] for t in meta["tic_id"]]
    meta["exptime"] = [products[t][2] for t in meta["tic_id"]]
    meta = meta.sample(frac=1.0, random_state=42)[COLUMNS]
    meta.to_csv(QUEUE_PATH, index=False)
    if reset_cursor or not os.path.exists(CURSOR_PATH):
        with open(CURSOR_PATH, "w") as f:
            f.write("0\n")
    print(f"Tamamlandi: {len(meta)} M/K cuce ({int(meta['known'].sum())} bilinen kontrol) -> {QUEUE_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="v4 M/K cuce TESS-SPOC kuyrugu")
    ap.add_argument("--sectors", default="85-86", help="ornek: 85-86 veya 80,83,85")
    ap.add_argument("--keep-controls", type=float, default=0.02)
    ap.add_argument("--keep-cursor", action="store_true")
    a = ap.parse_args()
    lo, _, hi = a.sectors.partition("-")
    secs = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.sectors.split(",")]
    build(secs, a.keep_controls, reset_cursor=not a.keep_cursor)
