import os
import glob
import argparse
import datetime
import numpy as np
import pandas as pd
import torch
from ai.model import load_checkpoint, normalize_scalars

PENDING_DIR = "pending_candidates"
TRIAGE_DIR = "triage_logs"
WEIGHTS_PATH = "ai/weights/astronet_tess.pt"
ACCEPTED_PIPELINE_VERSIONS = {"v2", "v3"}  # v1 maskesiz detrending: yalnizca acikca verilirse


def _batch_version(data):
    return str(data["pipeline_version"]) if "pipeline_version" in data else "v1"


def _triaged_tics(log_dir=TRIAGE_DIR):
    seen = set()
    for path in glob.glob(os.path.join(log_dir, "*_candidates.csv")):
        seen.update(pd.read_csv(path, dtype={"tic_id": str})["tic_id"].tolist())
    return seen


def score_batches(npz_paths=None, rank="sde", threshold=0.40, weights_path=WEIGHTS_PATH):
    """Adaylari siralar ve triyaj paketi yazar.

    rank="sde": vetoyu gecen tum adaylar, SDE'ye gore (v2 CNN SDE'yi gecene kadar varsayilan).
    rank="cnn": yalnizca CNN skoru >= threshold olanlar, skora gore.
    CNN skoru her iki modda da hesaplanip triyaj ekraninda bilgi olarak gosterilir.
    """
    explicit = bool(npz_paths)
    if not explicit:
        npz_paths = sorted(glob.glob(os.path.join(PENDING_DIR, "batch_*.npz")))
    if not npz_paths:
        print("Puanlanacak batch_*.npz dosyasi bulunamadi.")
        return None

    model, mean, scale = load_checkpoint(weights_path, map_location="cpu")

    all_tics, all_g, all_l, all_s, all_sde = [], [], [], [], []
    all_t0, all_sector, all_uri, all_ver, all_dv = [], [], [], [], []
    skipped_v1 = 0
    for path in npz_paths:
        data = np.load(path, allow_pickle=True)
        if len(data["tic_ids"]) == 0:
            continue
        # v1 gorunumleri maskesiz detrending ile uretildi; acikca verilmedikce karistirma
        if not explicit and _batch_version(data) not in ACCEPTED_PIPELINE_VERSIONS:
            skipped_v1 += 1
            continue
        all_tics.append(data["tic_ids"])
        all_g.append(data["global_views"])
        all_l.append(data["local_views"])
        all_s.append(data["scalars"])
        n = len(data["tic_ids"])
        all_sde.append(data["sde"] if "sde" in data else np.zeros(n, dtype=np.float32))
        # v2.1 oncesi batch'lerde yok: bilinmiyor olarak isaretle
        all_t0.append(data["t0"] if "t0" in data else np.full(n, np.nan))
        all_sector.append(data["sector"] if "sector" in data else np.full(n, -1, dtype=np.int16))
        all_uri.append(data["data_uri"].astype(str) if "data_uri" in data else np.full(n, ""))
        all_ver.append(np.full(n, _batch_version(data)))
        all_dv.append(data["has_spoc_dv"].astype(bool) if "has_spoc_dv" in data else np.zeros(n, dtype=bool))
    if skipped_v1:
        print(f"{skipped_v1} adet v1 batch atlandi (incelemek icin dosya yolunu acikca ver).")

    if not all_tics:
        print("Batch dosyalarinda aday bulunamadi.")
        return None

    tic_ids = np.concatenate(all_tics).astype(str)
    g_views = np.concatenate(all_g, axis=0)
    l_views = np.concatenate(all_l, axis=0)
    scalars = np.concatenate(all_s, axis=0)
    sdes = np.concatenate(all_sde, axis=0)
    t0s = np.concatenate(all_t0).astype(np.float64)
    sectors = np.concatenate(all_sector).astype(np.int16)
    uris = np.concatenate(all_uri).astype(str)
    versions = np.concatenate(all_ver).astype(str)
    has_dv = np.concatenate(all_dv).astype(bool)

    with torch.no_grad():
        g_t = torch.tensor(g_views, dtype=torch.float32).unsqueeze(1)
        l_t = torch.tensor(l_views, dtype=torch.float32).unsqueeze(1)
        s_t = torch.tensor(normalize_scalars(scalars, mean, scale), dtype=torch.float32)
        scores = model(g_t, l_t, s_t).squeeze(-1).numpy().astype(np.float32)

    # Onceki Pazarlarda karar verilen adaylari tekrar gosterme
    keep = ~np.isin(tic_ids, list(_triaged_tics()))
    n_triaged = int(np.sum(~keep))
    if rank == "cnn":
        keep &= scores >= threshold
        order_key = scores
    else:
        order_key = sdes

    kept = int(np.sum(keep))
    print(f"Toplam {len(tic_ids)} aday | daha once triyajlanan: {n_triaged} | siralama: {rank} | triyaja giden: {kept}")
    if kept == 0:
        return None

    order = np.argsort(-order_key[keep])
    out_stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    out_path = os.path.join(PENDING_DIR, f"scored_{out_stamp}.npz")

    np.savez_compressed(
        out_path,
        tic_ids=tic_ids[keep][order],
        global_views=g_views[keep][order],
        local_views=l_views[keep][order],
        scalars=scalars[keep][order],
        scores=scores[keep][order],
        sde=sdes[keep][order],
        t0=t0s[keep][order],
        sector=sectors[keep][order],
        data_uri=uris[keep][order],
        pipeline_version=versions[keep][order],
        has_spoc_dv=has_dv[keep][order],
        rank=np.array(rank),
    )
    print(f"Triyaja hazir paket kaydedildi: {out_path}")
    print(f"Incelemek icin: python triage.py {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Adaylari siralayip triyaj paketi uretir")
    parser.add_argument("paths", nargs="*", help="batch_*.npz dosyalari (varsayilan: tum v2 + v3 batch'leri)")
    parser.add_argument("--rank", choices=["sde", "cnn"], default="sde")
    parser.add_argument("--threshold", type=float, default=0.40, help="Yalnizca --rank cnn icin")
    args = parser.parse_args()
    score_batches(args.paths or None, rank=args.rank, threshold=args.threshold)
