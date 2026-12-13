import math
import os
import numpy as np
import pandas as pd

MGDL_TO_MMOLL = 18.0182


def _safe_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _bool_mask(series):
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def _robust_fit(x, y):
    """Kiugrásokra kevésbé érzékeny Theil-Sen illesztés (SciPy nélkül)."""
    n = len(x)
    if n < 8 or float(np.std(x)) < 0.03:
        return None
    slopes = []
    for i in range(n - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        valid = np.abs(dx) > 0.015
        if np.any(valid):
            slopes.append(dy[valid] / dx[valid])
    if slopes:
        all_slopes = np.concatenate(slopes)
        if len(all_slopes) >= 10:
            slope = float(np.median(all_slopes))
            intercept = float(np.median(y - slope * x))
            return slope, intercept, "robusztus"
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), "lineáris"


def _clamp_step(raw_pct, cap=20):
    if abs(raw_pct) < 5.0:
        return 0
    step = max(-cap, min(cap, int(round(raw_pct / 5.0) * 5)))
    if step == 0:
        step = 5 if raw_pct > 0 else -5
    return step


def build_advice(
    output_dir,
    start_date,
    end_date,
    start_hour,
    end_hour,
    target_mmol=5.5,
):
    df = _safe_csv(os.path.join(output_dir, "szurt_hajnali_adatok.csv"))
    avg_all = _safe_csv(os.path.join(output_dir, "otperces_atlagok.csv"))
    iob_diag = _safe_csv(os.path.join(output_dir, "iob_komponensek.csv"))
    f_avg = _safe_csv(os.path.join(output_dir, "aaps_elorejelzesek_otperces.csv"))

    lines = []
    lines.append(f"DIAGNÓZIS | {start_date} – {end_date} ({start_hour:02d}:00–{end_hour:02d}:00)")
    lines.append("=" * 44)

    if df.empty or avg_all.empty:
        lines.append("Nincs elég COB=0 és 100%-os profil melletti adat az elemzéshez.")
        return "\n".join(lines)

    avg = avg_all[_bool_mask(avg_all["megtartva_szurovel"])].copy() if "megtartva_szurovel" in avg_all.columns else avg_all.copy()
    if avg.empty:
        avg = avg_all.copy()

    total_days = int(df["date"].nunique()) if "date" in df.columns else 1
    expected_slots = max(1, (int(end_hour) - int(start_hour)) * 12)
    kept_slots = len(avg)
    cob0_coverage = min(100.0, kept_slots / expected_slots * 100.0)

    # 1. MINTA ÉS MEGBÍZHATÓSÁG
    lines.append("\n1. ADATMINŐSÉG ÉS MEGBÍZHATÓSÁG")
    lines.append(f"• Napok száma: {total_days} | Felhasznált 5p pontok: {kept_slots}/{expected_slots} ({cob0_coverage:.0f}%)")
    if total_days == 1:
        lines.append("• FIGYELEM: Csak 1 nap adata látszik! Egyetlen nap kilengései félrevihetnek – végleges profilváltás előtt futtasd le 5–7 napra.")
    elif total_days < 5:
        lines.append("• Mérsékelt mintaszám (2–4 nap): jó támpont, de 5–7+ napos medián ad biztosabb képet.")
    else:
        lines.append(f"• Megbízható többnapos minta ({total_days} nap mediánja).")

    med_sr = None
    if not iob_diag.empty and "sensitivityRatio" in iob_diag.columns:
        sr_sub = iob_diag[_bool_mask(iob_diag["megtartva_szurovel"])]["sensitivityRatio"].dropna() if "megtartva_szurovel" in iob_diag.columns else iob_diag["sensitivityRatio"].dropna()
        if not sr_sub.empty:
            med_sr = float(sr_sub.median())
            if med_sr >= 1.15:
                lines.append(f"• sensitivityRatio magas ({med_sr:.2f}): a loop belső referenciája +{(med_sr - 1) * 100:.0f}%-kal több bázishoz mér, ezért a negatív basaliob egy része ebből fakadhat.")
            elif med_sr <= 0.85:
                lines.append(f"• sensitivityRatio alacsony ({med_sr:.2f}): a loop −{(1 - med_sr) * 100:.0f}%-kal óvatosabb bázishoz mér.")
            else:
                lines.append(f"• sensitivityRatio közel normál ({med_sr:.2f}).")

    # 2. FELSŐ GÖRBE ELEMZÉSE
    lines.append("\n2. FELSŐ GÖRBE (MIÉRT TÉRT EL A CÉLTÓL?)")
    if f_avg.empty:
        lines.append("• Nincs előrejelzési adat ebben az időablakban.")
    else:
        ev = pd.to_numeric(f_avg["eventualBG"], errors="coerce")
        guard = pd.to_numeric(f_avg["minGuardBG"], errors="coerce")
        req = pd.to_numeric(f_avg["insulinReq"], errors="coerce")
        tbg = pd.to_numeric(f_avg["targetBG"], errors="coerce").fillna(target_mmol)

        med_ev = float(ev.median()) if ev.notna().any() else float("nan")
        med_guard = float(guard.median()) if guard.notna().any() else float("nan")
        med_tbg = float(tbg.median())
        lines.append(f"• Medián eventualBG: {med_ev:.1f} mmol/L | minGuardBG: {med_guard:.1f} | aktív cél: {med_tbg:.1f} mmol/L")

        valid_f = ev.notna() & tbg.notna()
        n_f = int(valid_f.sum())
        reasons_found = []

        if n_f > 0:
            high_ev = (ev > tbg + 1.0) & valid_f
            high_ev_frac = float(high_ev.sum() / n_f)
            low_guard_frac = float(((guard < 4.3) & guard.notna()).sum() / max(1, int(guard.notna().sum())))
            tt_high_frac = float((tbg > target_mmol + 0.8).sum() / len(tbg))
            guard_brake = float((high_ev & (guard < 4.5) & (req.fillna(0.0) <= 0.05)).sum() / n_f)
            under_dosed = float((high_ev & (guard >= 4.8) & (req.fillna(0.0) > 0.10)).sum() / n_f)
            osc_high = float((ev > 10.0).sum() / n_f)

            if tt_high_frac >= 0.25:
                reasons_found.append(f"• Magas Temp Target: az ablak {tt_high_frac * 100:.0f}%-ában emelt cél ({med_tbg:.1f} mmol/L) futott, így a loop szándékosan magasabban tartotta.")
            if guard_brake >= 0.15:
                reasons_found.append(f"• minGuardBG hipofék ({guard_brake * 100:.0f}%): az eventualBG cél felett járt, de a görbe eleji mélypont (<4,5 mmol/L) miatt a loop visszatartotta az inzulint (insulinReq ≈ 0).")
            if osc_high >= 0.15 and low_guard_frac >= 0.15:
                reasons_found.append("• Fűrészfog-hullámzás: a mély völgyek (<4,3) bázismegvonása negatív IOB-t halmoz fel, ami 10+ mmol/L-re löki az eventualBG-t, majd a korrekció visszalendíti.")
            if under_dosed >= 0.20:
                reasons_found.append(f"• Kevés/lassú inzulinhatás ({under_dosed * 100:.0f}%): biztonságos minGuardBG mellett folyamatos az insulinReq (>0,1 E), mégsem csökken eléggé — túl magas ISF, maxIOB/maxTBR korlát vagy elhúzódó felszívódás állhat mögötte.")
            if low_guard_frac >= 0.20 and high_ev_frac < 0.15:
                reasons_found.append(f"• Hipó-közeli nyomás ({low_guard_frac * 100:.0f}%): a minGuardBG gyakran 4,3 mmol/L alá süllyed, túl erős BAZ vagy korábbi bólus miatt.")

            excluded_ratio = max(0.0, (len(f_avg) - len(avg)) / max(1, len(f_avg)))
            if excluded_ratio >= 0.30:
                lines.append(f"• Megjegyzés: az ablak {excluded_ratio * 100:.0f}%-ában COB > 0 vagy ≠100% profil futott (étkezés/IC hatása erősen benne van a felső görbében).")

        if reasons_found:
            lines.extend(reasons_found)
        else:
            lines.append("• Az előrejelzések összességében célközeli, kiegyensúlyozott pályán futnak.")

    # 3. ALSÓ GÖRBE: BAZ ÉS ISF JAVASLATOK
    lines.append("\n3. ALSÓ GÖRBE: BAZ ÉS ISF JAVASLAT (COB=0, 100%)")
    sub = avg[["DEV_plot", "negative_bgi"]].dropna()
    med_isf_mmol = None
    if "variable_sens" in avg.columns and avg["variable_sens"].notna().any():
        med_isf_mmol = float(avg["variable_sens"].median()) / MGDL_TO_MMOLL

    mean_baz = float(avg["BAZ"].mean()) if "BAZ" in avg.columns and avg["BAZ"].notna().any() else None
    mean_tbr = float(avg["TBR"].mean()) if "TBR" in avg.columns and avg["TBR"].notna().any() else None

    if len(sub) < 8:
        lines.append("• Túl kevés megtartott pont (<8) a BAZ/ISF becsléshez.")
    else:
        x = sub["negative_bgi"].to_numpy(dtype=float)
        y = sub["DEV_plot"].to_numpy(dtype=float)
        fit = _robust_fit(x, y)

        # BAZ becslés
        if fit is not None:
            slope, intercept, mode_name = fit
            hourly_dev = intercept * 12.0
            lines.append(f"• Regresszió ({mode_name}, {len(sub)} pont): BGI=0 eltolódás {intercept:+.3f} mmol/L/5p ({hourly_dev:+.2f}/óra) | ISF-meredekség {slope:+.2f}")
        else:
            slope = None
            med_dev = float(np.median(y))
            med_nbgi = float(np.median(x))
            hourly_dev = med_dev * 12.0
            lines.append(f"• Kis -BGI szórás ({float(np.std(x)):.3f}): medián DEV {med_dev:+.3f} mmol/L/5p ({hourly_dev:+.2f}/óra), medián -BGI {med_nbgi:+.3f}")

        if med_isf_mmol and med_isf_mmol > 0.1 and mean_baz and mean_baz > 0.01:
            est_dbaz = hourly_dev / med_isf_mmol
            raw_baz_pct = (est_dbaz / mean_baz) * 100.0
            safe_baz_step = _clamp_step(raw_baz_pct, cap=20)
            note_1day = " (csak 1 nap!)" if total_days == 1 else ""
            if safe_baz_step == 0:
                lines.append(f"• BAZ javaslat{note_1day}: 0% — gyakorlatilag rendben (becsült eltérés: {est_dbaz:+.2f} U/h, {raw_baz_pct:+.0f}%).")
            else:
                lines.append(f"• BAZ javaslat{note_1day}: {safe_baz_step:+d}% biztonságos lépés (nyers DEV-becslés: {est_dbaz:+.2f} U/h, azaz {raw_baz_pct:+.0f}%).")
        else:
            lines.append("• BAZ %: nem számítható (hiányzó profil BAZ vagy VSENS adat).")

        if mean_baz is not None and mean_tbr is not None and mean_baz > 0.01:
            tbr_pct = (mean_tbr - mean_baz) / mean_baz * 100.0
            lines.append(f"• Tényleges TBR vs. Profil BAZ: {mean_tbr:.2f} vs. {mean_baz:.2f} U/h ({tbr_pct:+.0f}%).")

        # ISF becslés
        bgi_span = float(np.percentile(x, 90) - np.percentile(x, 10))
        bgi_max = float(np.max(x))
        if fit is not None and bgi_span >= 0.08 and bgi_max >= 0.06:
            raw_isf_pct = -slope * 100.0
            if abs(raw_isf_pct) > 60:
                lines.append(f"• ISF jelzés: extrém meredekség ({raw_isf_pct:+.0f}%) — valószínűleg hirtelen hipó-visszapattanás vagy jelöletlen CH torzítja.")
            else:
                safe_isf_step = _clamp_step(raw_isf_pct, cap=20)
                if safe_isf_step == 0:
                    lines.append(f"• ISF javaslat: 0% — rendben (becslés: {raw_isf_pct:+.0f}%).")
                else:
                    lines.append(f"• ISF javaslat: {safe_isf_step:+d}% (nyers becslés: {raw_isf_pct:+.0f}%). DynISF-nél ez a Dynamic ISF Adjustment Factor % ellentétes irányú módosításának felel meg.")
        else:
            lines.append("• ISF javaslat: ebből az ablakból nem választható szét stabilan (nincs elég erős bólus/SMB -BGI csúcs).")

    # 4. 3 ÓRÁS IDŐBLOKKOK
    if "slot" in avg.columns and med_isf_mmol and med_isf_mmol > 0.1:
        lines.append("\n4. IDŐSÁVOK SZERINTI BONTÁS (3 ÓRÁS BLOKKOK)")
        block_count = 0
        for h0 in range(int(start_hour), int(end_hour), 3):
            h1 = min(int(end_hour), h0 + 3)
            blk = avg[(avg["slot"] >= h0 * 60) & (avg["slot"] < h1 * 60)]
            if len(blk) < 6:
                continue
            block_count += 1
            b_dev = float(blk["DEV_plot"].median())
            b_nbgi = float(blk["negative_bgi"].median())
            b_bg0 = float(blk["BG"].iloc[0])
            b_bg1 = float(blk["BG"].iloc[-1])
            b_baz = float(blk["BAZ"].mean()) if "BAZ" in blk.columns and blk["BAZ"].notna().any() else None
            b_tbr = float(blk["TBR"].mean()) if "TBR" in blk.columns and blk["TBR"].notna().any() else None

            if b_baz and b_baz > 0.01:
                b_pct = (b_dev * 12.0 / med_isf_mmol) / b_baz * 100.0
                b_step = _clamp_step(b_pct, cap=20)
                tbr_txt = f" | TBR/BAZ {b_tbr:.2f}/{b_baz:.2f}" if b_tbr is not None else ""
                note = " (keveredhet ISF-fel)" if abs(b_nbgi) >= 0.10 else ""
                lines.append(f"• {h0:02d}:00–{h1:02d}:00 ({len(blk)}p): BG {b_bg0:.1f}→{b_bg1:.1f} | DEV {b_dev:+.3f}{tbr_txt} → BAZ {b_step:+d}%{note}")
            else:
                lines.append(f"• {h0:02d}:00–{h1:02d}:00 ({len(blk)}p): BG {b_bg0:.1f}→{b_bg1:.1f} | DEV {b_dev:+.3f}")
        if block_count == 0:
            lines.append("• Egyik 3 órás blokkban sincs legalább 6 szűrt pont.")

    return "\n".join(lines)
