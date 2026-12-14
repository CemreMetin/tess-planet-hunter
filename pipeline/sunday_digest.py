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
from pipeline.telegram_notify import send_telegram_text

CURSOR_V4_PATH = os.path.join("data", "cursor_v4.txt")
QUEUE_V4_PATH = os.path.join("data", "tic_queue_v4.csv")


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

    recent_ready, recent_hold, recent_eb, recent_reject = [], 0, 0, 0
    for rec in an.get("candidates", {}).values():
        dt = _parse_utc(rec.get("vetted_utc"))
        if dt is None or dt < cutoff:
            continue
        v = rec.get("verdict")
        if v == "READY":
            recent_ready.append(rec)
        elif v == "HOLD":
            recent_hold += 1
        elif v == "EB_BYPRODUCT":
            recent_eb += 1
        elif v == "REJECT":
            recent_reject += 1

    recent_ready.sort(key=lambda r: -float(r.get("snr", 0.0)))
    counts = qs.get("counts", {})
    ready_total = int(counts.get("READY", 0))
    hold_total = int(counts.get("HOLD", 0))
    eb_total = int(counts.get("EB_BYPRODUCT", 0))
    b_target = int(qs.get("bundle_target", 5))
    a_target = int(qs.get("annual_target", 20))
    cur, q_total = _queue_progress(cursor_path, queue_path)

    lines = [
        f"☀️ TESS PAZAR ÖZETİ ({now.strftime('%Y-%m-%d')}, Son {days} Gün)",
        f"• Paket: {ready_total} / {b_target} READY | Yıllık Hedef: {ready_total} / {a_target}",
        f"• Kuyruk: {cur} / {q_total} yıldız tarandı",
        f"• Son {days} gün: {len(recent_ready)} READY | {recent_hold} HOLD | {recent_eb} EB_BYPRODUCT | {recent_reject} REJECT",
        f"• Toplam arşiv: {hold_total} HOLD | {eb_total} EB_BYPRODUCT",
        "",
    ]

    if recent_ready:
        lines.append("🪐 Yeni READY Gezegen Adayları:")
        for r in recent_ready[:15]:
            tic = str(r["tic_id"])
            lines.append(
                f"  - TIC {tic}: P={float(r['period']):.4f}g, Rp~{float(r['rp_rearth']):.2f} R⊕, "
                f"SNR={float(r['snr']):.1f} — https://exofop.ipac.caltech.edu/tess/target.php?id={tic}"
            )
    else:
        lines.append("Bu hafta yeni READY gezegen adayı çıkmadı.")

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
