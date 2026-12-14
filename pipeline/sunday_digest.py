"""Haftalik Pazar Ozeti (Sunday Digest) — TESS Gezegen Avcisi.

Son 7 gunde bulunan yeni READY gezegen adaylarini, HOLD / EB_BYPRODUCT / REJECT sayilarini
ve genel kuyruk/hedef ilerlemesini tek bir temiz Telegram ozetinde gonderir.

Kullanim:
  python -m pipeline.sunday_digest --dry-run
"""
import argparse
import datetime
import os

from pipeline.state import (
    QUEUE_STATUS_PATH, ANALYSIS_PATH, load_json, default_queue_status,
)
from pipeline.telegram_notify import send_telegram_text, progress_lines, tr_num

CURSOR_V4_PATH = os.path.join("data", "cursor_v4.txt")
QUEUE_V4_PATH = os.path.join("data", "tic_queue_v4.csv")
TR_MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
             "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")


def _parse_utc(ts):
    if not ts:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=datetime.timezone.utc)
    except Exception:
        return None


def _queue_progress(cursor_path=CURSOR_V4_PATH, queue_path=QUEUE_V4_PATH):
    cur = 0
    if os.path.exists(cursor_path):
        try:
            cur = int(open(cursor_path, "r", encoding="utf-8").read().strip())
        except Exception:
            cur = 0
    total = 0
    if os.path.exists(queue_path):
        try:
            with open(queue_path, "r", encoding="utf-8") as fh:
                total = max(sum(1 for _ in fh) - 1, 0)
        except Exception:
            total = 0
    return cur, total


def build_sunday_digest(
    queue_status=None,
    analysis=None,
    days=7,
    now_utc=None,
    cursor_path=CURSOR_V4_PATH,
    queue_path=QUEUE_V4_PATH,
):
    qs = queue_status if queue_status is not None else load_json(QUEUE_STATUS_PATH, default_queue_status())
    an = analysis if analysis is not None else load_json(ANALYSIS_PATH, {"candidates": {}})
    now = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    cutoff = now - datetime.timedelta(days=days)

    recent_ready = []
    for rec in an.get("candidates", {}).values():
        dt = _parse_utc(rec.get("vetted_utc"))
        if dt is not None and dt >= cutoff and rec.get("verdict") == "READY":
            recent_ready.append(rec)

    recent_ready.sort(key=lambda r: -float(r.get("snr", 0.0)))
    hold_total = int(qs.get("counts", {}).get("HOLD", 0))
    cur, q_total = _queue_progress(cursor_path, queue_path)

    lines = [f"🪐 TESS · Haftalık Özet ({now.day} {TR_MONTHS[now.month - 1]})", ""]
    if recent_ready:
        lines.append("Yeni gezegen adayları:")
        for r in recent_ready[:15]:
            tic = str(r["tic_id"])
            url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}"
            lines.append(
                f'• <a href="{url}">TIC {tic}</a> · {tr_num(r["period"], 2)} gün · ~{tr_num(r["rp_rearth"], 1)} Dünya yarıçapı'
            )
        if len(recent_ready) > 15:
            lines.append(f"• +{len(recent_ready) - 15} aday daha")
    else:
        lines.append("Bu hafta yeni gezegen adayı çıkmadı.")
    lines += [f"Taranan: {tr_num(cur)} / {tr_num(q_total)} yıldız", ""]
    if hold_total > 0:
        lines.append(f"⏳ İnceleme bekleyen: {hold_total}")
    lines += [*progress_lines("Paket", qs), "", "Sistem kendi kendine taramaya devam ediyor."]

    return "\n".join(lines)


def send_sunday_digest(
    status_path=QUEUE_STATUS_PATH,
    analysis_path=ANALYSIS_PATH,
    days=7,
    dry_run=False,
    send_text_fn=None,
):
    qs = load_json(status_path, default_queue_status())
    an = load_json(analysis_path, {"candidates": {}})
    msg = build_sunday_digest(qs, an, days=days)
    if dry_run:
        print("----- [DRY-RUN SUNDAY DIGEST] -----")
        print(msg)
        return msg

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[sunday-digest] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID tanimli degil; atlandi.")
        return msg

    (send_text_fn or send_telegram_text)(token, chat_id, msg)
    print("[sunday-digest] Telegram ozeti gonderildi.")
    return msg


def main(argv=None):
    ap = argparse.ArgumentParser(description="Haftalik Pazar TESS Telegram ozeti")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true", help="Gercek Telegram atmadan stdout'a yaz")
    ap.add_argument("--status-path", default=QUEUE_STATUS_PATH)
    ap.add_argument("--analysis-path", default=ANALYSIS_PATH)
    args = ap.parse_args(argv)
    send_sunday_digest(status_path=args.status_path, analysis_path=args.analysis_path, days=args.days, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
