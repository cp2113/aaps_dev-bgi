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
            return slope, intercept
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def _clamp_step(raw_pct, cap=15):
    if abs(raw_pct) < 4.0:
        return 0
    step = max(-cap, min(cap, int(round(raw_pct / 5.0) * 5)))
    if step == 0:
        step = 5 if raw_pct > 0 else -5
    return step


def _analyze_latest_upper(f_raw, df, target_mmol):
    lines = ["[FELSŐ GÖRBE — AKTUÁLIS ÁLLAPOT]"]
    if f_raw.empty or "timestamp" not in f_raw.columns:
        lines.append("• Nincs aktuális előrejelzési adat.")
        return lines

    f = f_raw.copy()
    f["_dt"] = pd.to_datetime(f["timestamp"], errors="coerce", utc=True)
    f = f.dropna(subset=["_dt"]).sort_values("_dt")
    if f.empty:
        lines.append("• Nincs értelmezhető időbélyeg az előrejelzésekben.")
        return lines

    last = f.iloc[-1]
    hhmm = str(last["timestamp"])[11:16]
    ev = pd.to_numeric(last.get("eventualBG"), errors="coerce")
    guard = pd.to_numeric(last.get("minGuardBG"), errors="coerce")
    pred = pd.to_numeric(last.get("minPredBG"), errors="coerce")
    req = pd.to_numeric(last.get("insulinReq"), errors="coerce")
    tbg = pd.to_numeric(last.get("targetBG"), errors="coerce")
    if not np.isfinite(tbg):
        tbg = float(target_mmol)

    def fmt(val, dec=1):
        return f"{val:.{dec}f}" if val is not None and np.isfinite(val) else "—"

    lines.append(
        f"• Időpont: {hhmm} | eventualBG: {fmt(ev)} | minGuardBG: {fmt(guard)} | "
        f"minPredBG: {fmt(pred)} | cél: {fmt(tbg)} | insulinReq: {fmt(req, 2)} E"
    )

    # Utolsó szűrt pontból IOB/BG/DEV ha ugyanabból a ~10 percből van
    if not df.empty and "timestamp" in df.columns:
        d = df.copy()
        d["_dt"] = pd.to_datetime(d["timestamp"], errors="coerce", utc=True)
        d = d.dropna(subset=["_dt"]).sort_values("_dt")
        if not d.empty:
            d_last = d.iloc[-1]
            diff_min = abs((last["_dt"] - d_last["_dt"]).total_seconds()) / 60.0
            if diff_min <= 10.0:
                bg_v = pd.to_numeric(d_last.get("BG"), errors="coerce")
                iob_v = pd.to_numeric(d_last.get("IOB"), errors="coerce")
                dev_v = pd.to_numeric(d_last.get("DEV_plot"), errors="coerce")
                lines.append(
                    f"• Pillanatnyi állapot (COB=0): BG {fmt(bg_v)} | IOB {fmt(iob_v, 2)} E | DEV {fmt(dev_v, 3)}"
                )

    if not np.isfinite(ev):
        lines.append("• Az eventualBG hiányzik az utolsó rekordból.")
        return lines

    req_val = float(req) if np.isfinite(req) else 0.0
    guard_ok = not np.isfinite(guard) or guard >= 4.5
    pred_ok = not np.isfinite(pred) or pred >= (tbg - 0.2)

    if ev <= tbg + 0.5 and (not np.isfinite(guard) or guard >= 4.3):
        lines.append("• Helyzet: Az eventualBG a célérték közelében van, nincs akadályozott korrekció.")
        return lines

    if np.isfinite(guard) and guard < 4.3 and ev <= tbg + 0.5:
        lines.append(f"• Akadály: minGuardBG alacsony ({guard:.1f}), ezért a loop hipovédelem miatt visszavesz.")
        lines.append("• Javaslat: Hagyd dolgozni a védelmet, vagy alacsony cukor esetén pici gyors CH.")
        return lines

    # Magasan van az eventualBG (ev > tbg + 0.5)
    if req_val <= 0.05:
        if tbg > target_mmol + 0.8:
            lines.append(f"• Akadályozó változó: targetBG ({tbg:.1f} mmol/L) — aktív magas Temp Target tartja vissza az insulinReq-et.")
            lines.append("• Kizökkentés: Ha nem sport/hipóvédelem miatt kell, töröld vagy vedd lejjebb a Temp Targetet.")
        elif not guard_ok:
            lines.append(f"• Akadályozó változó: minGuardBG ({guard:.1f} < 4,5) — az elején mélypontot lát az AAPS, ezért tiltja az inzulint.")
            lines.append("• Kizökkentés: Ne adj vakon bólust; ha tartósan stagnál magasan, az alsó BAZ-csökkentéssel simítható a völgy.")
        elif not pred_ok:
            lines.append(f"• Akadályozó változó: minPredBG ({pred:.1f} < cél {tbg:.1f}) — a predikció később még cél alá csúszik, ezért kivár.")
            lines.append("• Kizökkentés: Várj 15–20 percet; ha továbbra is beragad, egy rövid +10–15%-os Profil Switch segíthet.")
        else:
            lines.append("• Akadályozó változó: maxIOB limit, friss csökkenő delta (minDelta) vagy negatív DEV foghatja meg az insulinReq-et.")
            lines.append("• Kizökkentés: Ellenőrizd az aktív IOB / maxIOB korlátot; ha 30+ perce áll, óvatos kézi korrekció vagy +10% profil.")
    else:
        lines.append(f"• Az insulinReq NEM áll ({req_val:.2f} E-t kér), mégis magasan van az eventualBG ({ev:.1f}).")
        lines.append("• Lehetséges fék: maxBasal / maxSMB limit, túl magas ISF, aktív COB vagy lassú kanül-felszívódás.")
        lines.append("• Kizökkentés: Nézd meg, leadja-e a kért adagot; ha >1–2 órája stagnál, kanülellenőrzés vagy átmeneti +10–15% profil.")

    return lines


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
    f_raw = _safe_csv(os.path.join(output_dir, "aaps_elorejelzesek_nyers.csv"))

    lines = [f"ELEMZÉS | {start_date} – {end_date} ({start_hour:02d}:00–{end_hour:02d}:00)", ""]
    lines.extend(_analyze_latest_upper(f_raw, df, target_mmol))
    lines.append("")
    lines.append("[ALSÓ GÖRBE — KONZERVATÍV BAZ / ISF BECSLÉS]")

    if df.empty or avg_all.empty:
        lines.append("• Nincs elég szűrt (COB=0, 100%) adat a becsléshez.")
        return "\n".join(lines)

    avg = avg_all[_bool_mask(avg_all["megtartva_szurovel"])].copy() if "megtartva_szurovel" in avg_all.columns else avg_all.copy()
    if avg.empty:
        avg = avg_all.copy()

    total_days = int(df["date"].nunique()) if "date" in df.columns else 1
    sub = avg[["DEV_plot", "negative_bgi"]].dropna()

    med_isf_mmol = None
    if "variable_sens" in avg.columns and avg["variable_sens"].notna().any():
        med_isf_mmol = float(avg["variable_sens"].median()) / MGDL_TO_MMOLL

    mean_baz = float(avg["BAZ"].mean()) if "BAZ" in avg.columns and avg["BAZ"].notna().any() else None
    mean_tbr = float(avg["TBR"].mean()) if "TBR" in avg.columns and avg["TBR"].notna().any() else None

    if len(sub) < 6:
        lines.append(f"• Túl kevés szűrt pont ({len(sub)} db) a megbízható becsléshez.")
        return "\n".join(lines)

    x = sub["negative_bgi"].to_numpy(dtype=float)
    y = sub["DEV_plot"].to_numpy(dtype=float)
    fit = _robust_fit(x, y)

    if fit is not None:
        slope, intercept = fit
        hourly_dev = intercept * 12.0
    else:
        slope = None
        hourly_dev = float(np.median(y)) * 12.0

    # BAZ javaslat (konzervatív, max ±15%)
    if med_isf_mmol and med_isf_mmol > 0.1 and mean_baz and mean_baz > 0.01:
        est_dbaz = hourly_dev / med_isf_mmol
        raw_baz_pct = (est_dbaz / mean_baz) * 100.0
        baz_step = _clamp_step(raw_baz_pct, cap=15)
        tbr_info = ""
        if mean_tbr is not None:
            tbr_pct = (mean_tbr - mean_baz) / mean_baz * 100.0
            tbr_info = f" | TBR/BAZ: {mean_tbr:.2f}/{mean_baz:.2f} ({tbr_pct:+.0f}%)"
        lines.append(
            f"• BAZ javaslat ({total_days} nap, {len(sub)}p): {baz_step:+d}% "
            f"(nyers DEV: {est_dbaz:+.2f} U/h, {raw_baz_pct:+.0f}%{tbr_info})"
        )
    else:
        lines.append(f"• BAZ javaslat: nem számítható (hiányzó BAZ/VSENS; medián DEV: {float(np.median(y)):+.3f})")

    # ISF javaslat (konzervatív, max ±15%)
    bgi_span = float(np.percentile(x, 90) - np.percentile(x, 10))
    bgi_max = float(np.max(x))
    if fit is not None and bgi_span >= 0.06 and bgi_max >= 0.04:
        raw_isf_pct = -slope * 100.0
        if abs(raw_isf_pct) > 65:
            lines.append(f"• ISF javaslat: torzított meredekség ({raw_isf_pct:+.0f}%, hirtelen CH/visszapattanás miatt nem javasolt).")
        else:
            isf_step = _clamp_step(raw_isf_pct, cap=15)
            lines.append(
                f"• ISF javaslat: {isf_step:+d}% (nyers: {raw_isf_pct:+.0f}% — DynISF-nél ellentétes irányú Adj. Factor %)"
            )
    else:
        lines.append("• ISF javaslat: ebből az ablakból nem becsülhető (nincs elég erős bólus/SMB -BGI csúcs).")

    if not iob_diag.empty and "sensitivityRatio" in iob_diag.columns:
        sr = iob_diag["sensitivityRatio"].dropna()
        if not sr.empty:
            med_sr = float(sr.median())
            if abs(med_sr - 1.0) >= 0.15:
                lines.append(f"• Megj.: sensitivityRatio = {med_sr:.2f} (belső bázis-referencia {(med_sr - 1) * 100:+.0f}%-on).")

    # Kompakt 3 órás bontás
    if "slot" in avg.columns and med_isf_mmol and med_isf_mmol > 0.1 and mean_baz:
        blk_lines = []
        for h0 in range(int(start_hour), int(end_hour), 3):
            h1 = min(int(end_hour), h0 + 3)
            blk = avg[(avg["slot"] >= h0 * 60) & (avg["slot"] < h1 * 60)]
            if len(blk) < 6:
                continue
            b_dev = float(blk["DEV_plot"].median())
            b_baz = float(blk["BAZ"].mean()) if "BAZ" in blk.columns and blk["BAZ"].notna().any() else mean_baz
            if b_baz > 0.01:
                b_pct = (b_dev * 12.0 / med_isf_mmol) / b_baz * 100.0
                b_step = _clamp_step(b_pct, cap=15)
                blk_lines.append(f"{h0:02d}–{h1:02d}: BAZ {b_step:+d}% (DEV {b_dev:+.3f})")
        if blk_lines:
            lines.append("• Sávok: " + " | ".join(blk_lines))

    return "\n".join(lines)
