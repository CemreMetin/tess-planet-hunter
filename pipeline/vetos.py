import numpy as np
from astropy.timeseries import LombScargle

MAX_DUTY_CYCLE = 0.10  # Gecis suresi / periyot; ustu yildiz degiskenligi veya ayrilmamis ikili
PULSATOR_AMP_RATIO = 0.30  # Gecis disi sinus genligi >= 0.3 x derinlik: "gecis" yildizin kendi dalgasi
PULSATOR_SNR = 10.0  # Genlik / genlik hatasi; gurultu dalgalanmalarini veto etmemek icin
# |P / P_LS - k| < 0.05 ise P, P_LS'nin k. kati. Mutlak tolerans: goreli tolerans buyuk k'da tesaduf eslesmesi uretir.
# k sinirsiz (P / 0.02 g'e kadar): 0.5 g BLS alt siniri / 0.04-0.15 g delta Scuti -> k ~ 3-12 (VSX test: k=9 vakalari)
HARMONIC_TOL = 0.05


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


def run_analytical_vetos(time, flux, period, t0, duration, r_star):
    """Duty cycle, tek-cift derinlik farki (Odd-Even), gezegen yaricapi ve ikincil tutulma vetolari.

    metrics["veto"]: "duty_cycle" | "pulsator" | "eb" | "other" (gecen adayda yok).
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

    transit_num = np.round((time - t0) / period)
    odd_mask = (transit_num % 2 != 0) & (np.abs(phase) < half_dur_phase)
    even_mask = (transit_num % 2 == 0) & (np.abs(phase) < half_dur_phase)

    # Faz sinirinda (+0.5 / -0.5) sarilan ikincil tutulmayi tam yakala
    sec_mask = np.abs(np.abs(phase) - 0.5) < half_dur_phase
    out_mask = (np.abs(phase) > 2.0 * half_dur_phase) & (~sec_mask)

    if np.sum(odd_mask) < 3 or np.sum(even_mask) < 3:
        return False, "Yetersiz gecis noktasi", {"veto": "other", "duty": float(duty)}

    baseline = float(np.median(flux[out_mask])) if np.any(out_mask) else 1.0
    depth_odd = baseline - float(np.median(flux[odd_mask]))
    depth_even = baseline - float(np.median(flux[even_mask]))

    err_odd = float(np.std(flux[odd_mask])) / np.sqrt(np.sum(odd_mask))
    err_even = float(np.std(flux[even_mask])) / np.sqrt(np.sum(even_mask))
    denom = np.sqrt(err_odd**2 + err_even**2)
    z_odd_even = abs(depth_odd - depth_even) / denom if denom > 0 else 0.0

    avg_depth = max(0.0, (depth_odd + depth_even) / 2.0)
    r_planet_jup = (r_star * np.sqrt(avg_depth)) / 0.10045 if r_star > 0 else 0.0

    base_metrics = {
        "depth": float(avg_depth),
        "rp": float(r_planet_jup),
        "z_odd_even": float(z_odd_even),
        "duty": float(duty),
        "puls_note": puls_note,
    }
    eb = {**base_metrics, "type": "EB", "veto": "eb"}

    if avg_depth <= 0.0:
        return False, "Pozitif gecis derinligi yok", {**base_metrics, "veto": "other"}

    if z_odd_even > 3.0:
        return False, f"Cift Yildiz (Odd-Even Z={z_odd_even:.2f})", eb

    if r_planet_jup > 2.0:
        return False, f"Yildiz Boyutu (Rp={r_planet_jup:.2f} R_Jup)", eb

    if np.sum(sec_mask) >= 3:
        depth_sec = baseline - float(np.median(flux[sec_mask]))
        err_sec = float(np.std(flux[sec_mask])) / np.sqrt(np.sum(sec_mask))
        if depth_sec > 0.5 * avg_depth and err_sec > 0 and depth_sec > 3.0 * err_sec:
            return False, "Ikincil Tutulma Saptandi", eb

    return True, "Gecti", base_metrics
