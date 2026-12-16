import json
import os
import re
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


def _safe_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _bool_mask(series):
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def _robust_fit(x, y):
    n = len(x)
    if n < 6 or float(np.std(x)) < 0.03:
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


def _fmt(val, dec=1):
    if val is None:
        return "—"
    try:
        v = float(val)
        return f"{v:.{dec}f}" if np.isfinite(v) else "—"
    except (TypeError, ValueError):
        return "—"


def _interpret_reason(reason, ev, guard, pred, tbg, req, target_mmol):
    r = reason or ""
    rl = r.lower()

    if ev is not None and tbg is not None and ev <= tbg + 0.5 and (guard is None or guard >= 4.3):
        return (
            "• Helyzet: Az eventualBG a célérték közelében van, nincs beragadás.",
            None,
        )

    if req is not None and req <= 0.05:
        if tbg is not None and tbg > target_mmol + 0.8:
            return (
                f"• Akadály (valós): Aktív magas Temp Target ({tbg:.1f} mmol/L) tartja vissza az inzulint.",
                "• Kizökkentés: Ha nem sport/hipóvédelem miatt van fent, kapcsold ki vagy vedd lejjebb a Temp Targetet.",
            )
        if re.search(r"maxiob|max_iob", rl):
            return (
                "• Akadály (AAPS reason): Elérte a maxIOB korlátot, ezért nem enged több inzulint.",
                "• Kizökkentés: Ellenőrizd az IOB és a maxIOB határt; csak indokolt esetben adj kézi korrekciót.",
            )
        if (guard is not None and guard < 4.5) or re.search(
            r"minguardbg\s+[-+]?\d+(?:[.,]\d+)?\s*<|too low|zero temp", rl
        ):
            return (
                f"• Akadály (valós): minGuardBG ({_fmt(guard)}) miatt hipovédelmi fék állítja meg az insulinReq-et.",
                "• Kizökkentés: Ne adj vakon bólust; ha tartósan hullámzik, az alsó BAZ finomítása simítja ki a völgyet.",
            )

        delta_hold = bool(
            re.search(
                r"min\.?\s*delta[^;]*<[^;]*exp\.?\s*delta|falling|expecteddelta|wait|hold|shortavgdelta|longavgdelta",
                rl,
            )
        )
        no_temp = bool(re.search(r"no temp required|keeping|~\s*req|adequate", rl))

        if delta_hold and no_temp:
            return (
                "• Akadály (AAPS reason): A Min. Delta kisebb az elvártnál (Exp. Delta), ezért csak az alapbázist kéri, ami már közel azonos a futó TBR-rel (no temp required).",
                "• Kizökkentés: Várj 15–20 percet; ha továbbra is felfelé stagnál, egy rövid +10%-os Profil Switch segíthet.",
            )
        if delta_hold:
            return (
                "• Akadály (AAPS reason): Gyorsabb esés / az elvártnál alacsonyabb delta miatt kivár az algoritmus.",
                "• Kizökkentés: Várj 15–20 percet, most nem biztonságos rátölteni.",
            )
        if pred is not None and tbg is not None and pred < tbg - 0.2:
            return (
                f"• Akadály (valós): minPredBG ({pred:.1f} < cél {tbg:.1f}) miatt később cél alá várja a cukrot.",
                "• Kizökkentés: Várj 15–20 percet; ha továbbra is stagnál, egy rövid +10%-os Profil Switch segíthet.",
            )
        if re.search(r"maxsafebasal|maxbasal", rl):
            return (
                "• Akadály (AAPS reason): maxBasal / maxSafeBasal korlát fogja vissza.",
                "• Kizökkentés: Ellenőrizd a pumpa/AAPS maxBasal beállítását.",
            )
        if no_temp:
            return (
                "• Akadály (AAPS reason): A jelenlegi TBR/IOB már fedezi a kért ütemet (no temp required).",
                "• Kizökkentés: Ha mégis régóta áll magasan, a futó IOB lecsengése után +10% profil segíthet.",
            )
        return (
            "• Akadály: Lásd közvetlenül az alábbi nyers AAPS reason üzenetet.",
            None,
        )

    return (
        f"• Az insulinReq NEM áll ({_fmt(req, 2)} E-t kér), mégis magas az eventualBG ({_fmt(ev)}).",
        "• Kizökkentés: Nézd meg a leadott TBR/SMB-t; ha >1–2 órája stagnál, kanülellenőrzés vagy emelt profil.",
    )


def _analyze_latest_upper(latest, f_raw, target_mmol):
    lines = ["[PILLANATNYI ÁLLAPOT]"]

    if latest:
        hhmm = latest.get("hhmm", "—")
        bg = latest.get("bg")
        iob = latest.get("iob")
        cob = latest.get("cob")
        ev = latest.get("eventualBG")
        guard = latest.get("minGuardBG")
        pred = latest.get("minPredBG")
        tbg = latest.get("targetBG") if latest.get("targetBG") is not None else float(target_mmol)
        req = latest.get("insulinReq")
        rate = latest.get("rate")
        dur = latest.get("duration")
        units = latest.get("units")
        dev = latest.get("dev")
        bgi = latest.get("bgi")
        reason = latest.get("reason", "")

        tbr_txt = f" | TBR: {rate:.2f} U/h ({int(dur or 0)}p)" if rate is not None else ""
        smb_txt = f" | SMB: {units:.2f} E" if units is not None and units > 0 else ""
        lines.append(
            f"• Időpont: {hhmm} | BG: {_fmt(bg)} | IOB: {_fmt(iob, 2)} E | COB: {_fmt(cob, 0)} g{tbr_txt}{smb_txt}"
        )
        lines.append(
            f"• eventualBG: {_fmt(ev)} | minGuardBG: {_fmt(guard)} | minPredBG: {_fmt(pred)} | cél: {_fmt(tbg)} | insulinReq: {_fmt(req, 2)} E"
        )
        if dev is not None or bgi is not None:
            lines.append(f"• AAPS Dev (30p): {_fmt(dev, 2)} | BGI (5p): {_fmt(bgi, 2)}")

        msg, hint = _interpret_reason(reason, ev, guard, pred, tbg, req, target_mmol)
        lines.append(msg)
        if hint:
            lines.append(hint)
        if reason:
            lines.append(f"• AAPS reason: {reason}")
        return lines

    if f_raw.empty or "timestamp" not in f_raw.columns:
        lines.append("• Nincs aktuális előrejelzési adat.")
        return lines

    f = f_raw.copy()
    f["_dt"] = pd.to_datetime(f["timestamp"], errors="coerce", utc=True)
    f = f.dropna(subset=["_dt"]).sort_values("_dt")
    if f.empty:
        lines.append("• Nincs értelmezhető időbélyeg.")
        return lines

    last = f.iloc[-1]
    ev = pd.to_numeric(last.get("eventualBG"), errors="coerce")
    guard = pd.to_numeric(last.get("minGuardBG"), errors="coerce")
    pred = pd.to_numeric(last.get("minPredBG"), errors="coerce")
    req = pd.to_numeric(last.get("insulinReq"), errors="coerce")
    tbg = pd.to_numeric(last.get("targetBG"), errors="coerce")
    if not np.isfinite(tbg):
        tbg = float(target_mmol)

    lines.append(
        f"• Időpont: {str(last['timestamp'])[11:16]} | eventualBG: {_fmt(ev)} | minGuardBG: {_fmt(guard)} | "
        f"minPredBG: {_fmt(pred)} | cél: {_fmt(tbg)} | insulinReq: {_fmt(req, 2)} E"
    )
    lines.append("• A nyers AAPS reason most nem volt elérhető (ellenőrizd a hálózatot).")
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
    latest = _safe_json(os.path.join(output_dir, "latest_status.json"))

    lines = [f"ELEMZÉS | {start_date} – {end_date} ({start_hour:02d}:00–{end_hour:02d}:00)", ""]
    lines.extend(_analyze_latest_upper(latest, f_raw, target_mmol))
    lines.append("")
    lines.append('["ZAJMENTES" PROFIL-ÁLLAPOT]')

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
        lines.append(f"• Túl kevés szűrt pont ({len(sub)} db) a becsléshez.")
        return "\n".join(lines)

    bg_vals = avg["BG"].dropna() if "BG" in avg.columns else pd.Series(dtype=float)
    bg_start = float(bg_vals.iloc[0]) if len(bg_vals) >= 2 else None
    bg_end = float(bg_vals.iloc[-1]) if len(bg_vals) >= 2 else None

    x = sub["negative_bgi"].to_numpy(dtype=float)
    y = sub["DEV_plot"].to_numpy(dtype=float)
    std_x = float(np.std(x))
    bgi_span = float(np.percentile(x, 90) - np.percentile(x, 10))
    bgi_max = float(np.max(x))

    has_isf_signal = (std_x >= 0.03) and (bgi_span >= 0.06) and (bgi_max >= 0.04)
    fit = _robust_fit(x, y) if has_isf_signal else None

    if fit is not None:
        slope, intercept = fit
        hourly_dev = intercept * 12.0
        hourly_dev_mean = hourly_dev
        baz_method = "regresszió BGI=0-ra"
    else:
        slope = None
        hourly_dev = float(np.median(y)) * 12.0
        hourly_dev_mean = float(np.mean(y)) * 12.0
        baz_method = "medián/átlag DEV (nincs bóluscsúcs)"

    # Nyers BAZ számítás + valóság-ellenőrzés
    tbr_pct = None
    if mean_baz is not None and mean_tbr is not None and mean_baz > 0.01:
        tbr_pct = (mean_tbr - mean_baz) / mean_baz * 100.0

    if med_isf_mmol and med_isf_mmol > 0.1 and mean_baz and mean_baz > 0.01:
        est_dbaz = hourly_dev / med_isf_mmol
        raw_baz_pct = (est_dbaz / mean_baz) * 100.0
        est_dbaz_mean = hourly_dev_mean / med_isf_mmol
        raw_baz_pct_mean = (est_dbaz_mean / mean_baz) * 100.0

        vsens_note = f", alacsony VSENS={med_isf_mmol:.2f} felnagyítja" if med_isf_mmol < 3.8 else f", VSENS: {med_isf_mmol:.2f}"
        if fit is not None:
            lines.append(
                f"• BAZ számított eltérés ({total_days} nap, {len(sub)}p, {baz_method}): {raw_baz_pct:+.1f}% ({est_dbaz:+.2f} U/h{vsens_note})"
            )
        else:
            lines.append(
                f"• BAZ számított eltérés ({total_days} nap, {len(sub)}p, {baz_method}): medián {raw_baz_pct:+.1f}% ({est_dbaz:+.2f} U/h) | átlag {raw_baz_pct_mean:+.1f}% ({est_dbaz_mean:+.2f} U/h{vsens_note})"
            )

        if tbr_pct is not None:
            bg_txt = f" | BG: {bg_start:.1f}→{bg_end:.1f}" if bg_start is not None and bg_end is not None else ""
            lines.append(
                f"• TBR vs. Profil BAZ: {mean_tbr:.2f} / {mean_baz:.2f} U/h ({tbr_pct:+.1f}%){bg_txt}"
            )
            if abs(raw_baz_pct - tbr_pct) >= 20.0:
                lines.append(
                    f"• Valóság-ellenőrzés: a DEV-alapú ({raw_baz_pct:+.1f}%) és a tényleges TBR/BAZ ({tbr_pct:+.1f}%) erősen eltér — oka lehet a hullámzás, az alacsony VSENS ({med_isf_mmol:.2f}) vagy az áthozott negatív IOB."
                )
            if raw_baz_pct <= -20.0 and tbr_pct >= -10.0 and bg_start is not None and bg_end is not None and (bg_end - bg_start) >= -0.2:
                lines.append(
                    f"• Figyelem: a BG közben {bg_start:.1f}→{bg_end:.1f} maradt/emelkedett majdnem normál TBR mellett ({tbr_pct:+.1f}%), ezért a TBR-eltérés reálisabb támpont a nyers DEV-nél."
                )
    else:
        lines.append(f"• BAZ eltérés: nem számítható (hiányzó BAZ/VSENS; medián DEV: {float(np.median(y)):+.3f})")

    # Nyers ISF számítás
    if fit is not None:
        raw_isf_pct = -slope * 100.0
        flag_txt = " [szélsőséges meredekség — CH/visszapattanás torzíthatja]" if abs(raw_isf_pct) > 65 else ""
        lines.append(
            f"• ISF számított eltérés: {raw_isf_pct:+.1f}% (meredekség: {slope:+.2f}; DynISF-nél ellentétes irányú Adj. Factor %){flag_txt}"
        )
    else:
        lines.append(
            f"• ISF eltérés: nem számítható megbízhatóan (nincs bólus/SMB -BGI csúcs; max -BGI: {bgi_max:+.2f}, sáv: {bgi_span:.2f})"
        )

    if not iob_diag.empty and "sensitivityRatio" in iob_diag.columns:
        sr = iob_diag["sensitivityRatio"].dropna()
        if not sr.empty:
            med_sr = float(sr.median())
            lines.append(
                f"• sensitivityRatio medián: {med_sr:.2f} (loop belső bázis-referencia: {(med_sr - 1) * 100:+.1f}%)"
            )

    # Vágatlan 3 órás sávos bontás
    if "slot" in avg.columns and med_isf_mmol and med_isf_mmol > 0.1 and mean_baz:
        lines.append("• 3 órás blokkok (nyers számított BAZ eltérés):")
        any_blk = False
        for h0 in range(int(start_hour), int(end_hour), 3):
            h1 = min(int(end_hour), h0 + 3)
            blk = avg[(avg["slot"] >= h0 * 60) & (avg["slot"] < h1 * 60)]
            if len(blk) < 4:
                continue
            b_dev_med = float(blk["DEV_plot"].median())
            b_dev_mean = float(blk["DEV_plot"].mean())
            b_baz = float(blk["BAZ"].mean()) if "BAZ" in blk.columns and blk["BAZ"].notna().any() else mean_baz
            b_tbr = float(blk["TBR"].mean()) if "TBR" in blk.columns and blk["TBR"].notna().any() else None
            b_bg = blk["BG"].dropna() if "BG" in blk.columns else pd.Series(dtype=float)
            bg_s = f"BG {float(b_bg.iloc[0]):.1f}→{float(b_bg.iloc[-1]):.1f} | " if len(b_bg) >= 2 else ""

            if b_baz > 0.01:
                any_blk = True
                b_pct_med = ((b_dev_med * 12.0) / med_isf_mmol / b_baz) * 100.0
                b_pct_mean = ((b_dev_mean * 12.0) / med_isf_mmol / b_baz) * 100.0
                tbr_str = f" | TBR/BAZ {b_tbr:.2f}/{b_baz:.2f} ({(b_tbr - b_baz) / b_baz * 100:+.0f}%)" if b_tbr is not None else ""
                lines.append(
                    f"  – {h0:02d}:00–{h1:02d}:00 ({len(blk)}p): {bg_s}BAZ med {b_pct_med:+.0f}% / átl {b_pct_mean:+.0f}%{tbr_str}"
                )
        if not any_blk:
            lines.append("  – Nincs legalább 4 szűrt pontot tartalmazó blokk.")

    return "\n".join(lines)
