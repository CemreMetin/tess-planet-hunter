"""Bulut tarama durumu: yarim gunluk tohum (seed), saat damgali batch adi ve seen_tics.json yeniden deneme kuyrugu.

Ag/API hatasi alan TIC'ler (download_fail, error, no_spoc_url) hemen red listesine alinmaz;
retry_queue icinde saklanip toplam 3 kez denenir, sonra gave_up_* olarak isaretlenir.
"""
import datetime
import json
import os

SEEN_STATE_PATH = os.path.join("data", "seen_tics.json")
AUTO_VET_DIR = "auto_vet"
PLOTS_DIR = os.path.join(AUTO_VET_DIR, "plots")
QUEUE_STATUS_PATH = os.path.join(AUTO_VET_DIR, "QUEUE_STATUS.json")
ANALYSIS_PATH = os.path.join(AUTO_VET_DIR, "ANALYSIS.json")
DOSSIER_PATH = os.path.join(AUTO_VET_DIR, "DOSSIER.md")
DEFAULT_BUNDLE_TARGET = 5
DEFAULT_ANNUAL_TARGET = 20
TRANSIENT_STATUSES = frozenset({"download_fail", "error", "no_spoc_url"})
MAX_RETRY_PER_RUN = 50
MAX_RETRY_ATTEMPTS = 3


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def save_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def default_queue_status():
    return {
        "bundle_target": DEFAULT_BUNDLE_TARGET,
        "annual_target": DEFAULT_ANNUAL_TARGET,
        "bundle_alerted": False,
        "counts": {"READY": 0, "HOLD": 0, "REJECT": 0, "EB_BYPRODUCT": 0},
        "notified_tics": [],
        "updated_utc": "",
    }


def half_day_seed(utc_now=None):
    """Yarim gunluk deterministik tohum: int(mjd * 2). Ayni gun 2 kosuda farkli tohum uretir."""
    dt = utc_now if utc_now is not None else datetime.datetime.now(datetime.timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    mjd = dt.timestamp() / 86400.0 + 40587.0
    return int(mjd * 2)


def batch_output_path(pending_dir, prefix="batch", utc_now=None):
    """Saat damgali cikti yolu: batch_YYYYMMDD_HH.npz. Ayni saatte ikinci kosuda ezmemek icin _MM ekler."""
    dt = utc_now if utc_now is not None else datetime.datetime.now(datetime.timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    base = os.path.join(pending_dir, f"{prefix}_{dt.strftime('%Y%m%d_%H')}.npz")
    if not os.path.exists(base):
        return base
    alt = os.path.join(pending_dir, f"{prefix}_{dt.strftime('%Y%m%d_%H%M')}.npz")
    if not os.path.exists(alt):
        return alt
    return os.path.join(pending_dir, f"{prefix}_{dt.strftime('%Y%m%d_%H%M%S')}.npz")


def load_seen_state(path=SEEN_STATE_PATH):
    """data/seen_tics.json yukler; yoksa bos iskelet dondurur."""
    default = {"seen": {}, "retry_queue": [], "last_seed": None, "updated_utc": ""}
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return default
        return {
            "seen": data.get("seen") if isinstance(data.get("seen"), dict) else {},
            "retry_queue": data.get("retry_queue") if isinstance(data.get("retry_queue"), list) else [],
            "last_seed": data.get("last_seed"),
            "updated_utc": str(data.get("updated_utc", "")),
        }
    except Exception:
        return default


def save_seen_state(state, path=SEEN_STATE_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _tic_key(tic_id, sector=""):
    sec = "" if sector is None else str(sector).strip()
    return f"{str(tic_id).strip()}:{sec}" if sec else str(tic_id).strip()


def is_seen(state, tic_id, sector=""):
    return _tic_key(tic_id, sector) in state["seen"]


def pop_retry_items(state, limit=MAX_RETRY_PER_RUN):
    """Sonraki kosuda tekrar denenecek ag-hatali hedefleri kuyruktan ceker."""
    items = list(state["retry_queue"][:limit])
    state["retry_queue"] = list(state["retry_queue"][limit:])
    return items


def record_scan_outcome(state, tic_id, status, sector="", row_meta=None):
    """Basarili analizi `seen`'e, ag/API hatasini `retry_queue`'ya yazar (en fazla MAX_RETRY_ATTEMPTS deneme)."""
    key = _tic_key(tic_id, sector)
    attempts = int((row_meta or {}).get("attempts", 0)) + 1
    if status in TRANSIENT_STATUSES and attempts < MAX_RETRY_ATTEMPTS:
        existing_keys = {_tic_key(x.get("tic_id", ""), x.get("sector", "")) for x in state["retry_queue"]}
        if key not in existing_keys:
            entry = {"tic_id": str(tic_id), "sector": str(sector or "")}
            if isinstance(row_meta, dict):
                for k in ("data_uri", "rad", "teff", "logg", "tmag", "exptime"):
                    if k in row_meta and row_meta[k] not in (None, ""):
                        entry[k] = str(row_meta[k])
            entry["attempts"] = attempts
            state["retry_queue"].append(entry)
    else:
        state["seen"][key] = f"gave_up_{status}" if status in TRANSIENT_STATUSES else status
        state["retry_queue"] = [
            x for x in state["retry_queue"]
            if _tic_key(x.get("tic_id", ""), x.get("sector", "")) != key
        ]
