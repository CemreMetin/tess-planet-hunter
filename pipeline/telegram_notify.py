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


def tr_num(value, digits=0):
    """Turkce sayi: 9.174 ve 4,30."""
    return f"{float(value):,.{digits}f}".translate(str.maketrans(",.", ".,"))


def progress_lines(label, queue_status):
    """Paket (10 blokluk cubuk) ve yillik hedef satirlari."""
    ready = int(queue_status.get("counts", {}).get("READY", 0))
    bundle = int(queue_status.get("bundle_target", 5))
    filled = min(ready * 10 // max(bundle, 1), 10)
    return [
        f"📦 {label}: {ready} / {bundle}  [{'█' * filled}{'░' * (10 - filled)}]",
        f"🎯 Yıllık hedef: {ready} / {int(queue_status.get('annual_target', 20))}",
    ]


def format_ready_message(rec, queue_status):
    """Tek hazir gezegen adayi icin Telegram mesaji (HTML yalnizca linkler icin)."""
    tic = str(rec["tic_id"])
    exofop_url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}"
    mast_url = f"https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=TIC+{tic}"
    odd_even = "Tek/çift uyumlu" if rec.get("odd_even_sigma") is not None else "Tek/çift ölçülemedi"
    ms = rec.get("multisector") or {}
    if ms.get("n_sectors"):
        comb = "?" if ms.get("combined_snr") is None else f"{tr_num(ms['combined_snr'], 1)}σ"
        loo = "yok" if ms.get("loo_snr") is None else f"{tr_num(ms['loo_snr'], 1)}σ"
        ms_line = f"• Çok-sektör: {ms['n_sectors']} sektör · birleşik {comb} · LOO {loo}"
    else:
        ms_line = "• Çok-sektör: ölçülmedi"
    return "\n".join([
        "🪐 Yeni gezegen adayı!",
        f"TIC {tic} · Sektör {rec.get('sector') or '?'}",
        "",
        f"• Dönem: {tr_num(rec.get('period', 0.0), 2)} gün · Boyut: ~{tr_num(rec.get('rp_rearth', 0.0), 1)} Dünya yarıçapı",
        f"• Derinlik: {tr_num(rec.get('depth_ppm', 0.0))} ppm · Sinyal: {tr_num(rec.get('snr', 0.0), 1)}σ",
        f"• Kontroller: {odd_even}, ikincil yok",
        ms_line,
        "• Öncelik: ExoFOP/eumemic temiz",
        *(["⚠️ SIMBAD bakılmadı (servis kapalı)"] if rec.get("simbad_unchecked") else []),
        "",
        *progress_lines("Gezegen Paketi", queue_status),
        "",
        f'<a href="{exofop_url}">ExoFOP</a> · <a href="{mast_url}">MAST</a>',
    ])


def format_bundle_complete_message(queue_status):
    ready = int(queue_status.get("counts", {}).get("READY", 0))
    bundle = int(queue_status.get("bundle_target", 5))
    return (
        f"🚀 TESS · Gezegen Paketi Doldu! ({ready} / {bundle})\n\n"
        f"{ready} güçlü gezegen adayı hazır. Müsait olduğunda inceleyip paylaşabiliriz."
    )


def send_telegram_text(token, chat_id, text, timeout=20):
    r = requests.post(
        TELEGRAM_API.format(token=token, method="sendMessage"),
        data={"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": "true"},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()


def send_telegram_photo(token, chat_id, photo_path, caption, timeout=30):
    with open(photo_path, "rb") as fh:
        r = requests.post(
            TELEGRAM_API.format(token=token, method="sendPhoto"),
            data={"chat_id": chat_id, "caption": caption[:1024], "parse_mode": "HTML"},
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
        if rec.get("verdict") == "READY" and not rec.get("prior_report") and str(rec.get("tic_id")) not in notified
    ]

    def _try_send(fn, *a):
        try:
            fn(token, chat_id, *a)
            return True
        except Exception as e:
            # str(e) bot token'li URL icerir; yalnizca tur ve HTTP kodu yazilir
            code = getattr(getattr(e, "response", None), "status_code", "")
            print(f"[telegram] gonderim basarisiz ({type(e).__name__} {code}); sonraki kosuda tekrar denenecek.")
            return False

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
            ok = _try_send(send_photo_fn, plot_path, msg) if has_plot else _try_send(send_text_fn, msg)
            if ok:
                notified.add(str(rec["tic_id"]))
                sent_ready.append(str(rec["tic_id"]))
                qs["notified_tics"] = sorted(notified)
                save_json(status_path, qs)

    bundle_sent = False
    ready_count = int(qs.get("counts", {}).get("READY", 0))
    bundle_target = int(qs.get("bundle_target", 5))
    if ready_count >= bundle_target and not qs.get("bundle_alerted", False):
        bmsg = format_bundle_complete_message(qs)
        if dry_run:
            print("----- [DRY-RUN TELEGRAM BUNDLE] -----")
            print(bmsg)
            bundle_sent = True
        elif _try_send(send_text_fn, bmsg):
            qs["bundle_alerted"] = True
            bundle_sent = True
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
