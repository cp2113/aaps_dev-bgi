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

    # 1. BAZ számítás és bizonyosság
    baz_conf = 100
    baz_reasons = []
    iob_distorted = False

    if not (med_isf_mmol and med_isf_mmol > 0.1 and mean_baz and mean_baz > 0.01):
        lines.append("• BAZ: nem meghatározható (bizonyosság: 0%)")
        lines.append("  Indok: hiányzó profil BAZ vagy VSENS adat.")
    else:
        if fit is not None:
            slope, intercept = fit
            raw_baz_pct = ((intercept * 12.0 / med_isf_mmol) / mean_baz) * 100.0
        else:
            slope = None
            raw_baz_pct = ((float(np.mean(y)) * 12.0 / med_isf_mmol) / mean_baz) * 100.0
            med_baz_pct = ((float(np.median(y)) * 12.0 / med_isf_mmol) / mean_baz) * 100.0
            if abs(raw_baz_pct - med_baz_pct) >= 15.0:
                baz_conf -= 15
                baz_reasons.append("erős hullámzás az ablakban")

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
        lines.append(f"• BAZ: {raw_baz_pct:+.0f}% (bizonyosság: {baz_conf}%)")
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
            lines.append(f"• Dynamic ISF Adjustment Factor %: {raw_diasf_pct:+.0f}% (bizonyosság: {diasf_conf}%)")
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
