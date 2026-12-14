"""TESS Gezegen Avcisi — Anlik Telegram Bildirim Modulu.

Yalnizca yeni READY gezegen adaylarinda (grafik + ozet) anlik bildirim gonderir.
HOLD adaylar icin spam yapmaz (Pazar ozetine girer).
Paket hedefi doldugunda tek seferlik (bundle_alerted) 'PAKET TAMAMLANDI!' alarmi atar.

Kullanim:
  python -m pipeline.telegram_notify --dry-run
"""
import argparse
import os
import requests

from pipeline.state import (
    QUEUE_STATUS_PATH, ANALYSIS_PATH, load_json, save_json, default_queue_status,
)

TELEGRAM_API = "https://api.telegram.org/bot{token}/{method}"


def format_ready_message(rec, queue_status):
    """Tek READY gezegen adayi icin temiz Telegram mesaji."""
    tic = str(rec["tic_id"])
    p = float(rec.get("period", 0.0))
    p_err = float(rec.get("period_err", 0.0))
    t0 = float(rec.get("t0", 0.0))
    depth = float(rec.get("depth_ppm", 0.0))
    rp_e = float(rec.get("rp_rearth", 0.0))
    rp_j = float(rec.get("rp_rjup", 0.0))
    snr = float(rec.get("snr", 0.0))
    oe = f"{rec['odd_even_sigma']:.2f}σ" if rec.get("odd_even_sigma") is not None else "n/a"
    sec = f"{float(rec.get('secondary_sigma', 0.0)):.2f}σ"
    counts = queue_status.get("counts", {})
    ready_n = int(counts.get("READY", 0))
    b_target = int(queue_status.get("bundle_target", 5))
    a_target = int(queue_status.get("annual_target", 20))

    exofop_url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}"
    mast_url = f"https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=TIC+{tic}"

    return (
        f"🪐 YENİ READY GEZEGEN ADAYI: TIC {tic}\n"
        f"• Sektör(ler): S{rec.get('sector', '?')}\n"
        f"• Periyot: {p:.5f} ± {p_err:.5f} gün | T0: {t0:.4f} BTJD\n"
        f"• Derinlik: {depth:.0f} ppm | Tahmini Rp: {rp_e:.2f} R⊕ ({rp_j:.2f} R_J)\n"
        f"• SNR: {snr:.1f} | Odd/Even: {oe} | Secondary: {sec}\n"
        f"• Paket: {ready_n} / {b_target} READY | Yıllık Hedef: {a_target}\n"
        f"• ExoFOP: {exofop_url}\n"
        f"• MAST: {mast_url}"
    )


def format_bundle_complete_message(queue_status):
    counts = queue_status.get("counts", {})
    ready_n = int(counts.get("READY", 0))
    b_target = int(queue_status.get("bundle_target", 5))
    a_target = int(queue_status.get("annual_target", 20))
    return (
        f"🚀 PAKET TAMAMLANDI!\n"
        f"TESS Gezegen Avcısı paket hedefine ulaştı: {ready_n} / {b_target} READY aday hazır!\n"
        f"Yıllık Hedef: {ready_n} / {a_target} | HOLD: {counts.get('HOLD', 0)} | EB: {counts.get('EB_BYPRODUCT', 0)}\n"
        f"ExoFOP-TESS / makale gönderimi için auto_vet/DOSSIER.md dosyasını inceleyebilirsin."
    )


def send_telegram_text(token, chat_id, text, timeout=20):
    r = requests.post(
        TELEGRAM_API.format(token=token, method="sendMessage"),
        data={"chat_id": chat_id, "text": text, "disable_web_page_preview": "true"},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()


def send_telegram_photo(token, chat_id, photo_path, caption, timeout=30):
    with open(photo_path, "rb") as fh:
        r = requests.post(
            TELEGRAM_API.format(token=token, method="sendPhoto"),
            data={"chat_id": chat_id, "caption": caption[:1024]},
            files={"photo": fh},
            timeout=timeout,
        )
    r.raise_for_status()
    return r.json()


def notify_new_ready(
    queue_status=None,
    analysis=None,
    status_path=QUEUE_STATUS_PATH,
    analysis_path=ANALYSIS_PATH,
    dry_run=False,
    send_text_fn=None,
    send_photo_fn=None,
):
    """Henuz bildirilmemis READY adaylar ve paket tamamlama alarmi icin bildirim gonderir."""
    qs = queue_status if queue_status is not None else load_json(status_path, default_queue_status())
    an = analysis if analysis is not None else load_json(analysis_path, {"candidates": {}})
    send_text_fn = send_text_fn or send_telegram_text
    send_photo_fn = send_photo_fn or send_telegram_photo

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not dry_run and (not token or not chat_id):
        print("[telegram] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID tanimli degil; bildirim atlandi.")
        return {"sent_ready": [], "bundle_alerted": False}

    notified = set(str(x) for x in qs.get("notified_tics", []))
    ready_new = [
        rec for rec in an.get("candidates", {}).values()
        if rec.get("verdict") == "READY" and str(rec.get("tic_id")) not in notified
    ]

    sent_ready = []
    for rec in ready_new:
        msg = format_ready_message(rec, qs)
        plot_path = rec.get("plot_path", "")
        has_plot = bool(plot_path and os.path.exists(plot_path))
        if dry_run:
            print("----- [DRY-RUN TELEGRAM READY] -----")
            if has_plot:
                print(f"[photo: {plot_path}]")
            print(msg)
            sent_ready.append(str(rec["tic_id"]))
        else:
            if has_plot:
                send_photo_fn(token, chat_id, plot_path, msg)
            else:
                send_text_fn(token, chat_id, msg)
            notified.add(str(rec["tic_id"]))
            sent_ready.append(str(rec["tic_id"]))

    bundle_sent = False
    ready_count = int(qs.get("counts", {}).get("READY", 0))
    bundle_target = int(qs.get("bundle_target", 5))
    if ready_count >= bundle_target and not qs.get("bundle_alerted", False):
        bmsg = format_bundle_complete_message(qs)
        if dry_run:
            print("----- [DRY-RUN TELEGRAM BUNDLE] -----")
            print(bmsg)
            bundle_sent = True
        else:
            send_text_fn(token, chat_id, bmsg)
            qs["bundle_alerted"] = True
            bundle_sent = True

    if not dry_run and (sent_ready or bundle_sent):
        qs["notified_tics"] = sorted(notified)
        save_json(status_path, qs)

    if dry_run and not sent_ready and not bundle_sent:
        print("[dry-run] Yeni bildirilecek READY aday veya paket alarmi yok.")
    return {"sent_ready": sent_ready, "bundle_alerted": bundle_sent}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Yeni READY TESS adaylari icin Telegram bildirimi")
    ap.add_argument("--dry-run", action="store_true", help="Gercek Telegram atmadan stdout'a yaz")
    ap.add_argument("--status-path", default=QUEUE_STATUS_PATH)
    ap.add_argument("--analysis-path", default=ANALYSIS_PATH)
    args = ap.parse_args(argv)
    notify_new_ready(status_path=args.status_path, analysis_path=args.analysis_path, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
