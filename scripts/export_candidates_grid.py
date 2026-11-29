import glob
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_latest_scored():
    files = sorted(glob.glob("pending_candidates/scored_*.npz"))
    return files[-1] if files else None


def export_grid(npz_path, out_dir="docs/review_pages", per_page=5):
    # Her scored paketini kendi tarihli alt klasorune arsivle (eskileri ezme)
    batch_tag = os.path.splitext(os.path.basename(npz_path))[0]
    target_dir = os.path.join(out_dir, batch_tag)
    os.makedirs(target_dir, exist_ok=True)

    data = np.load(npz_path, allow_pickle=True)
    tic_ids = data["tic_ids"]
    global_views = data["global_views"]
    local_views = data["local_views"]
    scalars = data["scalars"]
    scores = data["scores"] if "scores" in data else np.full(len(tic_ids), np.nan)

    total = len(tic_ids)
    n_pages = math.ceil(total / per_page)
    saved = []

    for page in range(n_pages):
        start = page * per_page
        end = min(start + per_page, total)
        rows = end - start

        fig, axes = plt.subplots(
            rows, 2, figsize=(13, 3.0 * rows), facecolor="#121212", squeeze=False
        )
        fig.suptitle(
            f"{os.path.basename(npz_path)}  —  Sayfa {page + 1}/{n_pages} (Aday {start + 1}-{end}/{total})",
            color="#ffffff",
            fontsize=12,
            y=0.995,
        )

        for r, idx in enumerate(range(start, end)):
            ax_g, ax_l = axes[r]
            g_flux = global_views[idx]
            l_flux = local_views[idx]
            P, depth, Rp, Rstar, Teff, dur_h = scalars[idx]
            score = scores[idx]
            score_str = f"%{score * 100:.1f}" if np.isfinite(score) else "N/A"

            for ax in (ax_g, ax_l):
                ax.set_facecolor("#1e1e1e")
                ax.axvline(0.0, color="#555555", linestyle=":", lw=1)
                ax.axhline(0.0, color="#444444", linestyle="--", lw=0.8)
                ax.grid(True, color="#2a2a2a", linestyle="--")
                ax.tick_params(colors="#888888", labelsize=8)

            ax_g.plot(np.linspace(-0.5, 0.5, len(g_flux)), g_flux, "o", color="#00F0FF", ms=2.5)
            ax_l.plot(np.linspace(-2, 2, len(l_flux)), l_flux, "s-", color="#39FF14", ms=3, lw=1.1)

            title = (
                f"#{idx + 1} TIC {tic_ids[idx]} | AI {score_str} | "
                f"P={P:.3f}g | {dur_h:.2f}s | {depth * 1e6:.0f}ppm | "
                f"Rp={Rp:.2f} Rj | R*={Rstar:.2f} Rs | {Teff:.0f}K"
            )
            ax_g.set_title(title, color="#00F0FF", fontsize=9, loc="left", family="monospace")
            ax_l.set_title("Lokal Gorunum", color="#aaaaaa", fontsize=8.5, loc="right")

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        out_path = os.path.join(target_dir, f"page_{page + 1}.png")
        fig.savefig(out_path, dpi=130, facecolor="#121212")
        plt.close(fig)
        saved.append(out_path)
        print(f"Kaydedildi: {out_path}")

    print(f"Toplam {total} aday {n_pages} sayfaya dokuldu -> {target_dir}/")


if __name__ == "__main__":
    npz = sys.argv[1] if len(sys.argv) >= 2 else find_latest_scored()
    if not npz or not os.path.exists(npz):
        print("scored_*.npz bulunamadi.")
        sys.exit(1)
    export_grid(npz)
