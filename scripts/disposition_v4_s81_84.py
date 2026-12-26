"""Paper 2 sample (S81-S84 M/K dwarfs) -> data/disposition_v4_s81_84.csv.

Same fixed rule as scripts.disposition_v4 (Paper 1), one change: tier 1 always includes the discovery TESS-SPOC sector
(multisector.load_sectors include=, 9f8cc56). Paper 1 ran before that fix, so its tier 1 could drop the FFI sector
whenever 2-min SPOC data existed.

Columns: category_rule (the fixed rule alone) and category_final (after the manual audits listed in MANUAL, each with
the date and evidence of the audit in audit_ref). Final vocabulary:
  periodic  PC, FA, EB, NEB, SYS (single-sector or inconsistent signal), FP (binary host / off-target / known variable),
            KNOWN (already a TOI), HOLD (weak, monitored, not in the candidate pool)
  single    pc, gap_edge, noise, asteroid, background, neb, EB, HOLD, excluded
A single-transit rule "pc" without its own audit becomes "excluded": the 2026-12-16 manual TESSCut pass
excluded every remaining rule pc but 20827517 (3 asteroids, 3 NEBs, 1 BY Dra, plus SB1 53758034) and did not keep the
per-star type, so only the aggregate is claimed.

python -m scripts.disposition_v4_s81_84 [--resume]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from scripts.disposition_v4 import SNR_MIN, _verdict, periodic_category, st_rows

SECTORS = [81, 82, 83, 84]
OUT = os.path.join("data", "disposition_v4_s81_84.csv")
D14, D15, D16 = (f"manual audit 2026-12-{d}" for d in (14, 15, 16))
AUTO = "auto-vet record"  # scripts.paper2_numbers counts this prefix as not inspected by hand
MANUAL = {  # tic -> (category_final, audit_ref); periodic and single kept apart by kind below
    "periodic": {
        "375939912": ("PC", "docs/results/TIC_375939912_audit.md"),
        "240488148": ("PC", "docs/results/TIC_240488148_audit.md"),
        "44453747": ("PC", "docs/results/TIC_44453747_audit.md"),
        "60717613": ("HOLD", f"{D14}: RUWE 2.83, Gaia companion at 1.22 arcsec"),
        "287927016": ("HOLD", f"{D14}: S15 difference image 82 arcsec off"),
        "248487834": ("HOLD", f"{D14}: weak, SNR 8.7, Gaia query empty"),
        "91170592": ("HOLD", f"{D14}: 3.5 sigma offset towards a 14.7 arcsec neighbour"),
        "265855820": ("HOLD", f"{D14}: single sector, SNR 7.2, not localised"),
        "299215538": ("SYS", f"{D15}: S83 only, 5 archival SPOC sectors MES 3.3"),
        "272099456": ("HOLD", f"{D15}: S56 4.4 sigma, T14 3.5 sigma too long"),
        "272783984": ("SYS", f"{D15}: S84 only, LOO 4.4"),
        "437737036": ("NEB", f"{D15}: FFI centroid on G=15.97 star 42.8 arcsec away"),
        "301945644": ("NEB", f"{D15}: centroid 69.5 arcsec, on ZTF19abzhijc"),
        "20635310": ("EB", f"{D15}: significant secondary, RUWE 1.77"),
        "150619115": ("FP", f"{D15}: Gaia NSS orbit P=490 d, RUWE 10.7"),
        "434217165": ("SYS", f"{D15}: per-sector periods disagree by 0.003 d"),
        "303193747": ("HOLD", f"{D15}: S84 dominated, LOO 4.9"),
        "270491526": ("FA", f"{D15}: per-sector periods scatter, all 3.0-4.6 sigma"),
        "150853165": ("SYS", f"{D15}: S57 and S84 peaks not linked by an integer cycle count"),
        "407304445": ("HOLD", f"{D15}: S83 only"),
        "429033836": ("SYS", f"{D15}: S84 only, LOO 4.3"),
        "314909608": ("EB", f"{D15}: odd-even difference, true P = 2.266 d"),
        "97249935": ("NEB", f"{D15}: S56 centroid 23 arcsec (8.3 sigma)"),
        "405736604": ("NEB", f"{D15}: centroid 76.5 arcsec (231 sigma)"),
        "440047212": ("FP", f"{D15}: S84 centroid 128 arcsec, no second-sector detection"),
        "395321246": ("NEB", f"{D15}: S83 centroid 98.8 arcsec toward a G=12.02 star"),
        "186874993": ("HOLD", f"{D15}: S56/S83 period difference 0.002 d, 42 arcsec neighbour 2 sigma"),
        "257220612": ("FP", f"{D15}: RUWE 5.23, 3 unresolved neighbours"),
        "188641597": ("FP", f"{D15}: RUWE 7.56, Gaia NSS"),
        "363902263": ("NEB", f"{AUTO}: centroid shift 14.5 sigma"),
        "188640773": ("FP", f"{AUTO}: centroid shift 6.5 sigma, RUWE 1.42"),
        "336692675": ("FP", f"{AUTO}: centroid shift 3.7 sigma, unresolved neighbour"),
        "440637485": ("SYS", f"{AUTO}: S84 only"),
        "434215191": ("SYS", f"{AUTO}: S84 only, LOO 4.4"),
        "18023492": ("EB", f"{D16}: odd-even difference"),
        "129640654": ("NEB", f"{D16}: 135 arcsec NEB"),
        "219883904": ("EB", f"{D16}: significant secondary"),
        "301791556": ("SYS", f"{D16}: asteroid crossing + systematics"),
        "212677978": ("HOLD", f"{D16}: 1 unresolved Gaia neighbour within 21 arcsec"),
        "217777222": ("FA", f"{D16}: LEO-vetter FA, not enough valid transits"),
        "258600353": ("SYS", f"{D14}: only 2 events, 4-11 h from data gaps, no event at the midpoint in S70, not localised"),
        "115480780": ("NEB", f"{D14}: difference image 34.9 arcsec off, 8.1 arcsec from a VSX EB with P = 2 x BLS period"),
        "408502549": ("HOLD", "rule PC at SNR 8.0 with the discovery sector; auto-vet SNR 6.41 was pre-fix; not re-audited"),
        "243156517": ("HOLD", "rule PC at SNR 7.5 with the discovery sector; auto-vet SNR 5.55 was pre-fix; not re-audited"),
        "21347755": ("EB", "auto-vet record: odd/even 3.12 sigma, EB at 2P"),
        "456644070": ("EB", "auto-vet record: secondary eclipse 4.66 sigma at phase 0.5"),
        "283789734": ("FP", "auto-vet record: VSX BY Dra variable ZTF J235808.51+223837.6"),
        "47762924": ("KNOWN", "blind control: already TOI-7691.01 on ExoFOP"),
    },
    "single": {
        "20827517": ("pc", "docs/results/TIC_20827517_duotransit.csv; ExoFOP 2026-12-17/18"),
        "435235950": ("EB", f"{D14}: S56 eclipses 17.7 % and 3.1 % on target"),
        "288621065": ("EB", f"{D14}: P=24.619 d, secondary at phase 0.45"),
        "365965604": ("neb", f"{D14}: signal on a neighbour ~46 arcsec away"),
        "248213009": ("HOLD", f"{D14}: single sector, SES 9, not localised"),
        "53758034": ("EB", f"{D16}: Gaia DR3 NSS SB1 P=32.23806 d, event at 56.000 orbits S17->S84"),
    },
}


def periodic_rows(cands, uris):
    from vetting import multisector, run_dossier
    rows = []
    for _, r in cands.iterrows():
        tic, P, t0, dur_h, sec = str(r.tic_id), float(r.period), float(r.t0), float(r.duration_h), int(r.sector)
        row = {"tic_id": tic, "kind": "periodic", "sector": sec, "sde": r.sde, "period": P, "depth_ppm": r.depth_ppm}
        try:
            ms = multisector.load_sectors(tic, P, t0, dur_h / 24, include=[(sec, uris[int(tic)])])
            best, _ = multisector.refine_bls(ms["time"], ms["flux"], ms["flux_err"], P, dur_h / 24)
            snr = best["snr"]
            row.update(period=best["period"], depth_ppm=best["depth"] * 1e6, n_sectors=len(ms["sectors"]), snr=snr)
        except Exception as ex:
            snr = np.nan
            row["error"] = f"{type(ex).__name__}: {ex}"[:150]
        verdict = _verdict(tic)
        if np.isfinite(snr) and snr >= SNR_MIN and verdict is None:
            try:
                verdict = run_dossier.run_one(tic, P, t0, dur_h)[0]["verdict"]
            except Exception as ex:
                row["error"] = f"dossier {type(ex).__name__}: {ex}"[:150]
        row["category_rule"], row["reason"] = periodic_category(snr, verdict)
        rows.append(row)
        print(f"{tic} {row['category_rule']} {row['reason'][:90]}", flush=True)
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="keep rule results already in OUT")
    a = ap.parse_args()
    q = pd.read_csv(os.path.join("data", "tic_queue_v4.csv"))
    q = q[q.sector.isin(SECTORS)]
    s = pd.read_csv(os.path.join("data", "scan_log_v4.csv"))
    s = s[s.tic_id.isin(q.tic_id)]
    assert len(s) == len(q) == s.tic_id.nunique()
    per, st = s[s.status == "candidate"], s[s.st_status == "st_candidate"]
    if a.resume and os.path.exists(OUT):
        df = pd.read_csv(OUT, dtype={"tic_id": str})
    else:
        uris = q.set_index("tic_id")["data_uri"]
        rows = periodic_rows(per, uris)
        for r in st_rows(st):
            r["category_rule"] = r.pop("category")
            rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(OUT, index=False)  # rule results first, so --resume never repeats the light-curve work
    df["category_final"], df["audit_ref"] = df.category_rule, ""
    for kind, table in MANUAL.items():
        for tic, (cat, ref) in table.items():
            m = (df.kind == kind) & (df.tic_id == tic)
            assert m.sum() == 1, f"{kind} {tic}: {m.sum()} rows"
            df.loc[m, ["category_final", "audit_ref"]] = [cat, ref]
    m = (df.kind == "single") & (df.category_final == "pc") & (df.audit_ref == "")
    assert m.sum() == 7, m.sum()  # 2026-12-16 pass: 3 asteroid + 3 NEB + 1 BY Dra
    df.loc[m, ["category_final", "audit_ref"]] = ["excluded", "rule pc; excluded in the manual TESSCut pass of 2026-12-16, per-star type not kept"]
    assert (df.kind == "periodic").sum() == len(per) and (df.kind == "single").sum() == len(st)
    assert set(df.tic_id[df.category_final.isin(["PC", "pc"])]) == {"375939912", "240488148", "44453747", "20827517"}
    df.to_csv(OUT, index=False)
    print(f"\n{len(s)} queue = scan-log rows, {int((s.status == 'download_fail').sum())} download_fail -> {OUT}")
    print(df.groupby(["kind", "category_rule"]).size().to_string())
    print(df.groupby(["kind", "category_final"]).size().to_string())
    print("rule != final:\n" + df[df.category_rule.str.lower() != df.category_final.str.lower()][
        ["tic_id", "kind", "category_rule", "category_final"]].to_string(index=False))


if __name__ == "__main__":
    main()
