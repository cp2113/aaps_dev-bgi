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


def _comma(val, dec=2, signed=False):
    if val is None or not np.isfinite(val):
        return "—"
    v = float(val)
    if abs(v) < (0.5 * (10 ** (-dec))):
        v = 0.0
    txt = f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
    return txt.replace(".", ",")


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
    sched_24h = _safe_json(os.path.join(output_dir, "profile_basal_24h.json"))

    lines = [f"ELEMZÉS | {start_date} – {end_date} ({start_hour:02d}:00–{end_hour:02d}:00)", ""]
    lines.extend(_analyze_latest_upper(latest, f_raw, target_mmol))
    lines.append("")
    lines.append('["ZAJMENTES" PROFIL-ÁLLAPOT]')

    if df.empty or avg_all.empty:
        lines.append("• BAZ: nem meghatározható (bizonyosság: 0%)")
        lines.append("  Indok: nincs elég COB=0 és 100%-os profil melletti adat.")
        lines.append("• Dynamic ISF Adjustment Factor %: nem meghatározható (bizonyosság: 0%)")
        lines.append("  Indok: nincs elég szűrt adat.")
        lines.append("• Másik időszak: válassz éjszakai (COB=0) sávot vagy több napot.")
        return "\n".join(lines)

    avg = avg_all[_bool_mask(avg_all["megtartva_szurovel"])].copy() if "megtartva_szurovel" in avg_all.columns else avg_all.copy()
    if avg.empty:
        avg = avg_all.copy()
    if "slot" in avg.columns:
        avg = avg.sort_values("slot")

    total_days = int(df["date"].nunique()) if "date" in df.columns else 1
    sub = avg[["DEV_plot", "negative_bgi"]].dropna()

    med_isf_mmol = None
    if "variable_sens" in avg.columns and avg["variable_sens"].notna().any():
        med_isf_mmol = float(avg["variable_sens"].median()) / MGDL_TO_MMOLL

    mean_baz = float(avg["BAZ"].mean()) if "BAZ" in avg.columns and avg["BAZ"].notna().any() else None

    if len(sub) < 6:
        lines.append("• BAZ: nem meghatározható (bizonyosság: 0%)")
        lines.append(f"  Indok: túl kevés szűrt pont ({len(sub)} db) ebben az időszakban.")
        lines.append("• Dynamic ISF Adjustment Factor %: nem meghatározható (bizonyosság: 0%)")
        lines.append("  Indok: túl kevés szűrt pont.")
        lines.append("• Másik időszak: válassz nyugodtabb (COB=0) sávot vagy több napot.")
        return "\n".join(lines)

    x = sub["negative_bgi"].to_numpy(dtype=float)
    y = sub["DEV_plot"].to_numpy(dtype=float)
    std_x = float(np.std(x))
    bgi_span = float(np.percentile(x, 90) - np.percentile(x, 10))
    bgi_max = float(np.max(x))

    has_isf_signal = (std_x >= 0.03) and (bgi_span >= 0.06) and (bgi_max >= 0.04)
    fit = _robust_fit(x, y) if has_isf_signal else None

    iob_vals = avg["IOB"].dropna() if "IOB" in avg.columns else pd.Series(dtype=float)
    start_iob = float(iob_vals.iloc[0]) if len(iob_vals) >= 1 else None

    med_sr = None
    if not iob_diag.empty and "sensitivityRatio" in iob_diag.columns:
        sr = iob_diag["sensitivityRatio"].dropna()
        if not sr.empty:
            med_sr = float(sr.median())

    last_prof = ""
    n_profs = 1
    if "profile" in df.columns:
        profs = df["profile"].dropna().astype(str).str.strip()
        profs = profs[profs != ""]
        if not profs.empty:
            last_prof = str(profs.iloc[-1])
            n_profs = int(profs.nunique())

    # 1. BAZ számítás (valós U/h igény alapján az utolsó profilhoz viszonyítva) és bizonyosság
    baz_conf = 100
    baz_reasons = []
    iob_distorted = False

    if not (med_isf_mmol and med_isf_mmol > 0.1 and mean_baz and mean_baz > 0.01):
        lines.append("• BAZ: nem meghatározható (bizonyosság: 0%)")
        lines.append("  Indok: hiányzó profil BAZ vagy VSENS adat.")
    else:
        raw_baz_pct = None
        if n_profs > 1 and sched_24h and {"date", "slot", "DEV_plot", "BAZ"}.issubset(df.columns):
            kept_slots = set(avg["slot"].astype(int)) if "slot" in avg.columns else set()
            agg_cols = [c for c in ("DEV_plot", "negative_bgi", "BAZ") if c in df.columns]
            dly = df.groupby(["date", "slot"], as_index=False)[agg_cols].median()
            if kept_slots:
                dly = dly[dly["slot"].astype(int).isin(kept_slots)].copy()
            dly = dly.dropna(subset=["DEV_plot", "BAZ"])
            if not dly.empty:
                dly["curr_baz"] = dly["slot"].map(
                    lambda s: sched_24h.get(str(int(s // 60)))
                )
                dly["curr_baz"] = pd.to_numeric(dly["curr_baz"], errors="coerce").fillna(dly["BAZ"])
                if fit is not None and "negative_bgi" in dly.columns:
                    slope_v = fit[0]
                    dev_eff = dly["DEV_plot"] - slope_v * dly["negative_bgi"].fillna(0.0)
                else:
                    dev_eff = dly["DEV_plot"]
                dly["diff_vs_curr"] = (dly["BAZ"] + (dev_eff * 12.0 / med_isf_mmol)) - dly["curr_baz"]
                slot_grp = dly.groupby("slot", as_index=False)[["diff_vs_curr", "curr_baz"]].median()
                ref_baz = float(slot_grp["curr_baz"].mean())
                if ref_baz > 0.01:
                    if fit is not None:
                        raw_baz_pct = (float(slot_grp["diff_vs_curr"].median()) / ref_baz) * 100.0
                    else:
                        raw_baz_pct = (float(slot_grp["diff_vs_curr"].mean()) / ref_baz) * 100.0
                        med_baz_pct = (float(slot_grp["diff_vs_curr"].median()) / ref_baz) * 100.0
                        if abs(raw_baz_pct - med_baz_pct) >= 15.0:
                            baz_conf -= 15
                            baz_reasons.append("erős hullámzás az ablakban")

        if raw_baz_pct is None:
            if fit is not None:
                slope, intercept = fit
                raw_baz_pct = ((intercept * 12.0 / med_isf_mmol) / mean_baz) * 100.0
            else:
                raw_baz_pct = ((float(np.mean(y)) * 12.0 / med_isf_mmol) / mean_baz) * 100.0
                med_baz_pct = ((float(np.median(y)) * 12.0 / med_isf_mmol) / mean_baz) * 100.0
                if abs(raw_baz_pct - med_baz_pct) >= 15.0:
                    baz_conf -= 15
                    baz_reasons.append("erős hullámzás az ablakban")

        if n_profs > 1 and last_prof:
            baz_reasons.append(f"{n_profs} profil az ablakban — a legutolsóhoz ({last_prof}) viszonyítva")

        if start_iob is not None:
            abs_iob = abs(start_iob)
            if abs_iob > 0.60:
                iob_distorted = True
                baz_conf -= 45 if abs_iob > 1.00 else 35
                baz_reasons.append(f"az induló IOB ({start_iob:+.2f} E) torzítja az első órákat")
            elif abs_iob > 0.30:
                baz_conf -= 15
                baz_reasons.append(f"az induló IOB ({start_iob:+.2f} E) enyhén torzíthatja a kezdést")

        if len(sub) < 12:
            baz_conf -= 35
            baz_reasons.append(f"kevés pont ({len(sub)} db)")
        elif len(sub) < 36:
            baz_conf -= 15
            baz_reasons.append(f"rövid ablak ({len(sub)} pont)")

        if total_days == 1:
            baz_conf -= 15
            baz_reasons.append("1 napos adat")
        elif total_days == 2:
            baz_conf -= 5

        if med_sr is not None and abs(med_sr - 1.0) >= 0.20:
            baz_conf -= 10
            baz_reasons.append(f"a loop érzékenysége eltolva ({(med_sr - 1) * 100:+.0f}%)")

        baz_conf = max(10, min(98, baz_conf))
        baz_disp = 0.0 if abs(raw_baz_pct) < 0.5 else raw_baz_pct
        lines.append(f"• BAZ: {baz_disp:+.0f}% (bizonyosság: {baz_conf}%)")
        if baz_reasons:
            lines.append(f"  Indok: {'; '.join(baz_reasons)}.")
        else:
            lines.append("  Indok: tiszta induló IOB és egyenletes adatsor.")

    # 2. Dynamic ISF Adjustment Factor % számítás és bizonyosság
    diasf_conf = 100
    diasf_reasons = []
    need_correction_window = False

    if fit is None:
        need_correction_window = True
        lines.append("• Dynamic ISF Adjustment Factor %: nem meghatározható (bizonyosság: 0%)")
        lines.append("  Indok: nincs elég erős bólus/SMB csúcs az ablakban.")
    else:
        slope = fit[0]
        if slope >= 0.85:
            lines.append("• Dynamic ISF Adjustment Factor %: nem meghatározható (bizonyosság: 10%)")
            lines.append("  Indok: szélsőséges meredekség (valószínűleg rejtett CH vagy visszapattanás torzítja).")
        else:
            raw_diasf_pct = (1.0 / (1.0 - slope) - 1.0) * 100.0
            if bgi_max < 0.08:
                diasf_conf -= 30
                diasf_reasons.append("gyenge bólus/SMB csúcs")
            elif bgi_max < 0.14:
                diasf_conf -= 15
                diasf_reasons.append("mérsékelt bólus/SMB csúcs")

            if bgi_span < 0.10:
                diasf_conf -= 15
                diasf_reasons.append("szűk -BGI tartomány")

            if total_days == 1:
                diasf_conf -= 20
                diasf_reasons.append("1 napos adat")
            elif total_days == 2:
                diasf_conf -= 10
                diasf_reasons.append("2 napos adat")

            if abs(slope) > 0.55:
                diasf_conf -= 30
                diasf_reasons.append("szélsőséges meredekség (CH/visszapattanás torzíthatja)")

            diasf_conf = max(10, min(95, diasf_conf))
            diasf_disp = 0.0 if abs(raw_diasf_pct) < 0.5 else raw_diasf_pct
            lines.append(f"• Dynamic ISF Adjustment Factor %: {diasf_disp:+.0f}% (bizonyosság: {diasf_conf}%)")
            if diasf_reasons:
                lines.append(f"  Indok: {'; '.join(diasf_reasons)}.")
            else:
                lines.append("  Indok: erős, tiszta korrekciós csúcsok alapján számolva.")

    # 3. Javaslat másik időszak vizsgálatához
    next_hints = []
    span_h = int(end_hour) - int(start_hour)
    if iob_distorted and span_h >= 4:
        clean_start = min(int(end_hour) - 1, int(start_hour) + 3)
        prev_txt = "tegnap 21:00–24:00-ra" if int(start_hour) < 3 else f"{int(start_hour) - 3:02d}:00–{int(start_hour):02d}:00-ra"
        next_hints.append(
            f"tiszta BAZ-hoz futtasd {clean_start:02d}:00–{int(end_hour):02d}:00-ra, a kezdő IOB okához pedig {prev_txt}"
        )
    elif iob_distorted:
        next_hints.append("tolj el az ablak kezdetét 2–3 órával későbbre a tiszta IOB-hoz")

    if need_correction_window or diasf_conf < 50:
        next_hints.append("Dynamic ISF Adjustment Factor %-hoz nézz egy korrekciós/étkezés utáni lecsengő sávot (pl. 09:00–15:00)")

    if total_days == 1 and not iob_distorted and not need_correction_window and (baz_conf < 75 or diasf_conf < 75):
        next_hints.append("stabilabb eredményhez futtasd az elmúlt 3–5 napra is")

    if next_hints:
        lines.append(f"• Másik időszak: {'; '.join(next_hints)}.")

    return "\n".join(lines)


def build_basal_table_html(output_dir, start_date, end_date, start_hour, end_hour):
    df = _safe_csv(os.path.join(output_dir, "szurt_hajnali_adatok.csv"))
    avg_all = _safe_csv(os.path.join(output_dir, "otperces_atlagok.csv"))
    sched_24h = _safe_json(os.path.join(output_dir, "profile_basal_24h.json"))

    # Globális ISF-meredekség korrekció (ha az ablakban van valódi korrekciós jel)
    global_slope = None
    global_isf = None
    if not avg_all.empty:
        avg = avg_all[_bool_mask(avg_all["megtartva_szurovel"])].copy() if "megtartva_szurovel" in avg_all.columns else avg_all.copy()
        if avg.empty:
            avg = avg_all.copy()
        if "variable_sens" in avg.columns and avg["variable_sens"].notna().any():
            global_isf = float(avg["variable_sens"].median()) / MGDL_TO_MMOLL
        sub = avg[["DEV_plot", "negative_bgi"]].dropna() if {"DEV_plot", "negative_bgi"}.issubset(avg.columns) else pd.DataFrame()
        if len(sub) >= 6:
            gx = sub["negative_bgi"].to_numpy(dtype=float)
            gy = sub["DEV_plot"].to_numpy(dtype=float)
            if float(np.std(gx)) >= 0.03 and float(np.percentile(gx, 90) - np.percentile(gx, 10)) >= 0.06 and float(np.max(gx)) >= 0.04:
                fit = _robust_fit(gx, gy)
                if fit is not None and abs(fit[0]) < 0.85:
                    global_slope = fit[0]

    daily = pd.DataFrame()
    total_days = 0
    prof_note = ""
    if not df.empty:
        total_days = int(df["date"].nunique()) if "date" in df.columns else 1
        if "profile" in df.columns:
            profs = df["profile"].dropna().astype(str).str.strip()
            profs = profs[profs != ""]
            if not profs.empty:
                last_prof = str(profs.iloc[-1])
                n_profs = int(profs.nunique())
                prof_note = (
                    f" | Profil: <b>{last_prof}</b> (több ({n_profs}) 100%-os profil az ablakban — a legutolsóhoz viszonyítva)"
                    if n_profs > 1 else f" | Profil: <b>{last_prof}</b>"
                )
        agg_cols = [c for c in ("DEV_plot", "negative_bgi", "IOB", "variable_sens", "BAZ", "sensitivityRatio") if c in df.columns]
        if {"date", "slot", "DEV_plot"}.issubset(df.columns):
            daily = df.groupby(["date", "slot"], as_index=False)[agg_cols].median().sort_values(["date", "slot"])
            if global_slope is not None and "negative_bgi" in daily.columns:
                daily["dev_corr"] = daily["DEV_plot"] - global_slope * daily["negative_bgi"].fillna(0.0)
            else:
                daily["dev_corr"] = daily["DEV_plot"]
            daily["hour"] = (daily["slot"] // 60).astype(int)

    rows_html = []
    total_curr = 0.0
    total_sugg = 0.0
    valid_curr_hours = 0
    modified_hours = 0

    for h in range(24):
        curr_baz = sched_24h.get(str(h))
        if curr_baz is not None:
            curr_baz = float(curr_baz)

        h_df = daily[daily["hour"] == h] if not daily.empty else pd.DataFrame()
        if curr_baz is None and not h_df.empty and "BAZ" in h_df.columns and h_df["BAZ"].notna().any():
            curr_baz = float(h_df["BAZ"].iloc[-1])

        pct = None
        conf = 0
        sugg_baz = None

        if int(start_hour) <= h < int(end_hour) and not h_df.empty and len(h_df) >= 4 and curr_baz and curr_baz > 0.01:
            h_isf = None
            if "variable_sens" in h_df.columns and h_df["variable_sens"].notna().sum() >= 3:
                h_isf = float(h_df["variable_sens"].median()) / MGDL_TO_MMOLL
            elif global_isf:
                h_isf = global_isf

            if h_isf and h_isf > 0.1:
                day_needs = []
                for _, d_grp in h_df.groupby("date"):
                    if len(d_grp) < 3:
                        continue
                    d_dev = float(d_grp["dev_corr"].mean())
                    d_baz = float(d_grp["BAZ"].mean()) if "BAZ" in d_grp.columns and d_grp["BAZ"].notna().any() else curr_baz
                    d_isf = float(d_grp["variable_sens"].median()) / MGDL_TO_MMOLL if "variable_sens" in d_grp.columns and d_grp["variable_sens"].notna().any() else h_isf
                    if d_baz > 0.01 and d_isf > 0.1:
                        day_needs.append(max(0.0, d_baz + (d_dev * 12.0 / d_isf)))

                if day_needs:
                    sugg_raw = float(np.median(day_needs))
                    sugg_baz = max(0.0, round(sugg_raw, 2))
                    pct = ((sugg_raw - curr_baz) / curr_baz) * 100.0
                    day_pcts = [((n - curr_baz) / curr_baz) * 100.0 for n in day_needs]
                    modified_hours += 1

                    # 4 összetevős bizonyossági mutató (0-98%)
                    pts_factor = min(1.0, len(h_df) / max(12.0, total_days * 8.0))
                    days_ratio = min(1.0, len(day_needs) / min(4.0, max(1.0, total_days)))
                    day_weight = 0.60 if total_days == 1 else (0.82 if total_days == 2 else 1.0)
                    cov_score = 35.0 * (0.5 * pts_factor + 0.5 * days_ratio * day_weight)

                    pts_vals = h_df["dev_corr"].to_numpy(dtype=float)
                    med_sign = np.sign(np.mean(pts_vals))
                    same_dir_pts = float(np.mean((pts_vals * med_sign > 0) | (np.abs(pts_vals) < 0.015)))
                    if len(day_pcts) >= 2:
                        same_dir_days = sum(
                            1 for p in day_pcts if (abs(pct) < 5.0 and abs(p) < 8.0) or (p * pct > 0)
                        ) / len(day_pcts)
                        dir_score = 30.0 * (0.65 * same_dir_days + 0.35 * same_dir_pts)
                    else:
                        dir_score = 30.0 * same_dir_pts

                    if len(day_pcts) >= 2:
                        spread = float(np.std(day_pcts))
                        mag_score = 20.0 * max(0.0, 1.0 - spread / 35.0)
                    else:
                        std_dev = float(np.std(pts_vals))
                        mag_score = 16.0 * max(0.0, 1.0 - std_dev / 0.15)
                    if abs(pct) > 45.0 and total_days <= 2:
                        mag_score = max(0.0, mag_score - 8.0)

                    clean_score = 15.0
                    if "IOB" in h_df.columns and h_df["IOB"].notna().any():
                        med_abs_iob = float(h_df["IOB"].abs().median())
                        if med_abs_iob > 0.60:
                            clean_score -= 10.0
                        elif med_abs_iob > 0.30:
                            clean_score -= 5.0
                    if "sensitivityRatio" in h_df.columns and h_df["sensitivityRatio"].notna().any():
                        med_sr = float(h_df["sensitivityRatio"].median())
                        if abs(med_sr - 1.0) >= 0.20:
                            clean_score -= 5.0
                    clean_score = max(0.0, clean_score)

                    conf = int(round(max(5.0, min(98.0, cov_score + dir_score + mag_score + clean_score))))

        if curr_baz is not None:
            valid_curr_hours += 1
            total_curr += curr_baz
            total_sugg += sugg_baz if sugg_baz is not None else curr_baz

        if pct is None:
            row_cls = "muted"
            diff_cls = ""
            diff_txt = "—"
            conf_txt = "0%"
            sugg_txt = "—"
        else:
            pct_round = 0 if abs(pct) < 0.5 else int(round(pct))
            row_cls = "low-conf" if conf < 40 else ""
            if pct_round > 0:
                diff_cls = "pos"
            elif pct_round < 0:
                diff_cls = "neg"
            else:
                diff_cls = ""
            diff_txt = f"{pct_round:+d}%" if pct_round != 0 else "0%"
            conf_txt = f"{conf}%"
            sugg_txt = _comma(sugg_baz, 2)

        curr_txt = _comma(curr_baz, 2) if curr_baz is not None else "—"
        rows_html.append(
            f"<tr class='{row_cls}'>"
            f"<td>{h}</td>"
            f"<td>{curr_txt}</td>"
            f"<td class='{diff_cls}'>{diff_txt}</td>"
            f"<td>{conf_txt}</td>"
            f"<td class='bold'>{sugg_txt}</td>"
            f"</tr>"
        )

    if valid_curr_hours > 0 and total_curr > 0.01:
        tot_pct = (total_sugg - total_curr) / total_curr * 100.0
        summary_txt = (
            f"Napi összbázis: <b>{_comma(total_curr, 2)} E</b> &rarr; "
            f"<b>{_comma(total_sugg, 2)} E</b> ({_comma(tot_pct, 1, signed=True)}%) "
            f"| Számított órák: {modified_hours}/24"
        )
    else:
        summary_txt = f"Számított órák: {modified_hours}/24 (nincs 24 órás profiladat)"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  body {{ font-family: sans-serif; margin: 8px; background: #ffffff; color: #222; }}
  .hdr {{ font-size: 12px; color: #444; margin-bottom: 6px; }}
  .sum {{ font-size: 13px; background: #f3f5f8; padding: 8px 10px; border-radius: 6px; margin-bottom: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; text-align: center; }}
  th {{ background: #eceff4; color: #222; font-weight: 600; padding: 7px 4px; border: 1px solid #d5d9e0; font-size: 11px; }}
  td {{ padding: 6px 4px; border: 1px solid #e1e4e8; }}
  tr.muted td {{ color: #999; background: #fafafa; }}
  tr.low-conf td {{ opacity: 0.65; }}
  td.pos {{ background: #e6f4ea; color: #137333; font-weight: 600; }}
  td.neg {{ background: #fce8e6; color: #c5221f; font-weight: 600; }}
  td.bold {{ font-weight: 600; }}
  .foot {{ font-size: 11px; color: #666; margin-top: 8px; line-height: 1.4; }}
</style>
</head>
<body>
  <div class="hdr">Zajmentes órás bázisütemek (COB=0, profil 100%) | {start_date} – {end_date} ({start_hour:02d}:00–{end_hour:02d}:00){prof_note}</div>
  <div class="sum">{summary_txt}</div>
  <table>
    <thead>
      <tr>
        <th>Kezdő idő</th>
        <th>Jelenlegi bázisütem</th>
        <th>Eltérés</th>
        <th>Bizonyosság</th>
        <th>Javasolt bázisütem</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
  <div class="foot">
    A <b>Bizonyosság</b> összetevői: adatlefedettség (napok/pontok), irány-egyöntetűség, napi eltérések stabilitása és IOB/érzékenységi tisztaság.
  </div>
</body>
</html>"""
    return html
