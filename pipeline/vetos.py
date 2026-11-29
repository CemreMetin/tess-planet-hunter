import numpy as np
from astropy.timeseries import LombScargle
from scipy.stats import binned_statistic

MAX_DUTY_CYCLE = 0.10  # Gecis suresi / periyot; ustu yildiz degiskenligi veya ayrilmamis ikili
PULSATOR_AMP_RATIO = 0.30  # Gecis disi sinus genligi >= 0.3 x derinlik: "gecis" yildizin kendi dalgasi
PULSATOR_SNR = 10.0  # Genlik / genlik hatasi; gurultu dalgalanmalarini veto etmemek icin
# |P / P_LS - k| < 0.05 ise P, P_LS'nin k. kati. Mutlak tolerans: goreli tolerans buyuk k'da tesaduf eslesmesi uretir.
# k sinirsiz (P / 0.02 g'e kadar): 0.5 g BLS alt siniri / 0.04-0.15 g delta Scuti -> k ~ 3-12 (VSX test: k=9 vakalari)
HARMONIC_TOL = 0.05
MAX_RP_JUP = 22.0 / 11.209  # 22 R_Earth (~1.963 R_Jup): ustu yildiz / kahverengi cuce
MIN_POINTS_PER_TRANSIT = 3
GAP_MIN_DAYS = 0.3
GAP_FRAC = 0.5  # Gecislerin >= yarisi bosluk kenarinda: isinma / momentum sistematigi
DMM_MAX = 1.5
DMM_SIGMA = 3.0
SHP_MAX = 0.6


def _sine_fit(time, flux, period):
    """Sabit periyotta dogrusal en kucuk kareler sinus fiti. Doner: (genlik, SNR)."""
    w = 2.0 * np.pi / period
    A = np.column_stack([np.sin(w * time), np.cos(w * time), np.ones_like(time)])
    coef, *_ = np.linalg.lstsq(A, flux, rcond=None)
    amp = float(np.hypot(coef[0], coef[1]))
    sigma = float(np.std(flux - A @ coef))
    amp_err = sigma * np.sqrt(2.0 / len(time)) if len(time) > 3 else np.inf
    return amp, (amp / amp_err if amp_err > 0 else 0.0)


def pulsator_check(time, flux, period, t0, duration):
    """SWEET + Lomb-Scargle harmonik testi: BLS kutusu yildizin sinus dalgasini mi katladi?

    Gecis disi noktalarda P/2, P, 2P ve (P = k x P_LS ise) P_LS'de sinus genligi olculur.
    Gecis disi kullanilir: gercek bir gecisin kutu seklinin P'deki Fourier bileseni testi kirletmesin.
    Doner: (veto_mi, metrics) — metrics: ls_period, sweet_snr, sweet_amp_ratio, harmonic_k.
    """
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    in_tr = np.abs(phase) < 0.5 * duration / period
    out_tr = np.abs(phase) > duration / period
    if np.sum(in_tr) < 3 or np.sum(out_tr) < 50:
        return False, {"ls_period": np.nan, "sweet_snr": 0.0, "sweet_amp_ratio": 0.0, "harmonic_k": 0}
    depth = float(np.median(flux[out_tr]) - np.median(flux[in_tr]))

    # 30 dk - P araliginda en guclu dalga (2 dk kadansta Nyquist cok daha yuksek)
    freq, power = LombScargle(time, flux).autopower(
        minimum_frequency=1.0 / max(period, 0.05), maximum_frequency=1.0 / 0.02, samples_per_peak=5
    )
    ls_period = float(1.0 / freq[np.argmax(power)])
    ratio = period / ls_period
    k = int(round(ratio))
    harmonic_k = k if k >= 1 and abs(ratio - k) < HARMONIC_TOL else 0

    tests = [0.5 * period, period, 2.0 * period] + ([ls_period] if harmonic_k else [])
    t_out, f_out = time[out_tr], flux[out_tr]
    fits = [_sine_fit(t_out, f_out, q) for q in tests]
    amp, snr = max(fits, key=lambda x: x[1])
    amp_ratio = amp / depth if depth > 0 else np.inf

    metrics = {"ls_period": ls_period, "sweet_snr": snr, "sweet_amp_ratio": amp_ratio, "harmonic_k": harmonic_k}
    return bool(snr >= PULSATOR_SNR and amp_ratio >= PULSATOR_AMP_RATIO), metrics


def _per_transit(time, flux, period, t0, duration, baseline, sigma):
    """Gozlenen her gecis (>= 3 nokta) icin orta zaman, derinlik ve hata. Hata = global gecis disi sigma / sqrt(n)."""
    epochs = np.round((time - t0) / period).astype(np.int64)
    in_tr = np.abs(time - (t0 + epochs * period)) < 0.5 * duration
    ep, counts = np.unique(epochs[in_tr], return_counts=True)
    keep = counts >= MIN_POINTS_PER_TRANSIT
    ep, counts = ep[keep], counts[keep]
    depths = np.array([baseline - float(np.mean(flux[in_tr & (epochs == e)])) for e in ep])
    return t0 + ep * period, depths, sigma / np.sqrt(counts)


def gap_fraction(time, mid_times, duration):
    """Gecis ortalarinin >= GAP_MIN_DAYS bosluk kenarina 2 x sure'den yakin olan orani."""
    t = np.sort(time)
    idx = np.where(np.diff(t) >= GAP_MIN_DAYS)[0]
    if len(idx) == 0 or len(mid_times) == 0:
        return 0.0
    edges = np.concatenate([t[idx], t[idx + 1]])
    dist = np.min(np.abs(mid_times[:, None] - edges[None, :]), axis=1)
    return float(np.mean(dist < 2.0 * duration))


def dmm_check(depths, errs):
    """Tek gecis baskinligi. Doner: (veto_mi, DMM).

    Veto icin uc kosul birden: DMM = max / medyan > 1.5, en derin gecisin medyandan fazlasi > 3 sigma,
    ve geri kalan gecislerin agirlikli ortalamasi sifirla uyumlu (< 3 sigma). Son kosul coklu deneme
    korumasi: 34 gecisli sig bir gezegende en derin gecis gurultuyle ~2.7 sigma yukari cikar ama
    geri kalanlar yine de anlamli bir derinlik tasir.
    """
    if len(depths) < 3 or not np.all(errs > 0):
        return False, np.nan
    j = int(np.argmax(depths))
    med = float(np.median(depths))
    dmm = depths[j] / med if med > 0 else np.inf
    err_med = 1.2533 * float(np.median(errs)) / np.sqrt(len(depths))
    excess = (depths[j] - med) / np.hypot(errs[j], err_med)
    rest_d, rest_w = np.delete(depths, j), 1.0 / np.delete(errs, j) ** 2
    rest_snr = float(np.sum(rest_d * rest_w) / np.sqrt(np.sum(rest_w)))
    return bool(dmm > DMM_MAX and excess > DMM_SIGMA and rest_snr < DMM_SIGMA), float(dmm)


def shp_metric(time, flux, period, t0, duration, baseline):
    """SHP = F_max / (F_max - F_min), faz katlanmis medyan-kutulu egride (kutu = sure / 2).

    Kutu medyani tekil aykiri noktalari bastirir; gercek gecis ~0, ters parlama / testere > 0.6.
    """
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    n_bins = max(int(np.ceil(2.0 * period / duration)), 10)
    binned, _, _ = binned_statistic(phase, flux - baseline, statistic="median", bins=n_bins, range=(-0.5, 0.5))
    f_max, f_min = np.nanmax(binned), np.nanmin(binned)
    return float(f_max / (f_max - f_min)) if f_max - f_min > 0 else 0.0


def run_analytical_vetos(time, flux, period, t0, duration, r_star):
    """Duty cycle, pulsator, gecis sayisi, Odd-Even, Rp, ikincil tutulma ve LEO FA (gap, DMM, SHP) vetolari.

    metrics["veto"]: "duty_cycle" | "pulsator" | "eb" | "gap" | "dmm" | "shp" | "other" (gecen adayda yok).
    metrics["fa_note"]: gecis sayisi ve FA metrikleri (two_transits / odd_even_skipped etiketleriyle).
    """
    time = np.asarray(time, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)

    duty = duration / period if period > 0 else np.inf
    if duty >= MAX_DUTY_CYCLE:
        return False, f"Duty cycle {duty:.2f} >= {MAX_DUTY_CYCLE:.2f}", {"veto": "duty_cycle", "duty": float(duty)}

    is_puls, puls = pulsator_check(time, flux, period, t0, duration)
    puls_note = f"ls_period={puls['ls_period']:.4f}d;sweet_snr={puls['sweet_snr']:.1f};amp_ratio={puls['sweet_amp_ratio']:.2f}"
    if is_puls:
        return False, f"Pulsator (k={puls['harmonic_k']});{puls_note}", {**puls, "veto": "pulsator", "duty": float(duty)}

    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    half_dur_phase = (duration / 2.0) / period
    in_tr = np.abs(phase) < half_dur_phase

    transit_num = np.round((time - t0) / period)
    odd_mask = (transit_num % 2 != 0) & in_tr
    even_mask = (transit_num % 2 == 0) & in_tr

    # Faz sinirinda (+0.5 / -0.5) sarilan ikincil tutulmayi tam yakala
    sec_mask = np.abs(np.abs(phase) - 0.5) < half_dur_phase
    out_mask = (np.abs(phase) > 2.0 * half_dur_phase) & (~sec_mask)
    if np.sum(out_mask) < 10:
        return False, "Yetersiz gecis disi nokta", {"veto": "other", "duty": float(duty)}
    baseline = float(np.median(flux[out_mask]))
    sigma = 1.4826 * float(np.median(np.abs(flux[out_mask] - baseline)))

    mid_times, depths, errs = _per_transit(time, flux, period, t0, duration, baseline, sigma)
    n_tr = len(depths)
    if n_tr < 2:
        return False, f"Yetersiz gecis sayisi (n={n_tr})", {"veto": "other", "duty": float(duty)}

    flags = [f"n_tr={n_tr}"] + (["two_transits"] if n_tr == 2 else [])
    # Gozlenen gecislerin hepsi ayni paritedeyse (aradaki gecis sektor boslugunda) odd-even tanimsiz: atla, eleme
    if np.sum(odd_mask) >= 3 and np.sum(even_mask) >= 3:
        depth_odd = baseline - float(np.median(flux[odd_mask]))
        depth_even = baseline - float(np.median(flux[even_mask]))
        err_odd = float(np.std(flux[odd_mask])) / np.sqrt(np.sum(odd_mask))
        err_even = float(np.std(flux[even_mask])) / np.sqrt(np.sum(even_mask))
        denom = np.sqrt(err_odd**2 + err_even**2)
        z_odd_even = abs(depth_odd - depth_even) / denom if denom > 0 else 0.0
        avg_depth = max(0.0, (depth_odd + depth_even) / 2.0)
    else:
        z_odd_even = np.nan
        avg_depth = max(0.0, baseline - float(np.median(flux[in_tr])))
        flags.append("odd_even_skipped")

    r_planet_jup = (r_star * np.sqrt(avg_depth)) / 0.10045 if r_star > 0 else 0.0
    gap_frac = gap_fraction(time, mid_times, duration)
    is_dmm, dmm = dmm_check(depths, errs)
    shp = shp_metric(time, flux, period, t0, duration, baseline)
    fa_note = ";".join(flags + [f"gap_frac={gap_frac:.2f}", f"dmm={dmm:.2f}", f"shp={shp:.2f}"])

    base_metrics = {
        "depth": float(avg_depth),
        "rp": float(r_planet_jup),
        "z_odd_even": float(z_odd_even),
        "duty": float(duty),
        "n_transits": n_tr,
        "gap_frac": gap_frac,
        "dmm": dmm,
        "shp": shp,
        "puls_note": puls_note,
        "fa_note": fa_note,
    }
    eb = {**base_metrics, "type": "EB", "veto": "eb"}

    if avg_depth <= 0.0:
        return False, "Pozitif gecis derinligi yok", {**base_metrics, "veto": "other"}

    if z_odd_even > 3.0:
        return False, f"Cift Yildiz (Odd-Even Z={z_odd_even:.2f})", eb

    if r_planet_jup > MAX_RP_JUP:
        return False, f"Yildiz Boyutu (Rp={r_planet_jup:.2f} R_Jup)", eb

    if np.sum(sec_mask) >= 3:
        depth_sec = baseline - float(np.median(flux[sec_mask]))
        err_sec = float(np.std(flux[sec_mask])) / np.sqrt(np.sum(sec_mask))
        if depth_sec > 0.5 * avg_depth and err_sec > 0 and depth_sec > 3.0 * err_sec:
            return False, "Ikincil Tutulma Saptandi", eb

    if gap_frac >= GAP_FRAC:
        return False, f"Bosluk kenari (gap_frac={gap_frac:.2f})", {**base_metrics, "veto": "gap"}

    if is_dmm:
        return False, f"Tek gecis baskin (DMM={dmm:.2f})", {**base_metrics, "veto": "dmm"}

    if shp > SHP_MAX:
        return False, f"Gecis sekli (SHP={shp:.2f})", {**base_metrics, "veto": "shp"}

    return True, "Gecti", base_metrics
