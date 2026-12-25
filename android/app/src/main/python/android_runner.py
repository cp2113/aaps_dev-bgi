import contextlib
from datetime import datetime, timedelta
import io
import json
import os
import traceback

import matplotlib.pyplot as plt
import pandas as pd
import dev_bgi_orig
import diag_advisor


def _fetch_latest_devicestatus(start_date, end_date, start_hour, end_hour):
    start = dev_bgi_orig.parse_day(start_date)
    end = dev_bgi_orig.parse_day(end_date) + timedelta(days=1)
    lo, hi = dev_bgi_orig.to_ms(start), dev_bgi_orig.to_ms(end)
    url = dev_bgi_orig.NS_URL.rstrip("/") + "/api/v1/devicestatus.json"
    params = {
        "find[created_at][$gte]": dev_bgi_orig.to_iso(lo),
        "find[created_at][$lt]": dev_bgi_orig.to_iso(hi),
        "sort[created_at]": -1,
        "count": 400,
    }
    resp = dev_bgi_orig.session.get(url, params=params, timeout=30)
    resp.raise_for_status()
    batch = resp.json()
    if not isinstance(batch, list):
        return {}

    best_t = -1
    best_info = {}
    mgdl = dev_bgi_orig.MGDL_TO_MMOLL

    for d in batch:
        t = dev_bgi_orig.numeric(d.get("date"))
        if t is None:
            t = dev_bgi_orig.from_iso(d.get("created_at"))
        if t is None or not (lo <= t < hi):
            continue
        stamp = datetime.fromtimestamp(t / 1000, dev_bgi_orig.TZ)
        if not (int(start_hour) <= stamp.hour < int(end_hour)):
            continue
        oa = d.get("openaps") or {}
        sug = oa.get("suggested") if isinstance(oa.get("suggested"), dict) else None
        ena = oa.get("enacted") if isinstance(oa.get("enacted"), dict) else None
        cand = sug or ena
        if not cand:
            continue
        if t > best_t:
            best_t = t
            iob_det = oa.get("iob") if isinstance(oa.get("iob"), dict) else {}
            iob_val = dev_bgi_orig.numeric(cand.get("IOB"))
            if iob_val is None:
                iob_val = dev_bgi_orig.numeric(iob_det.get("iob"))

            src_rate = ena if (ena and dev_bgi_orig.numeric(ena.get("rate")) is not None) else cand
            src_smb = ena if (ena and dev_bgi_orig.numeric(ena.get("units")) is not None) else cand

            ev = dev_bgi_orig.numeric(cand.get("eventualBG"))
            guard = dev_bgi_orig.numeric(cand.get("minGuardBG"))
            pred = dev_bgi_orig.numeric(cand.get("minPredBG"))
            if guard is None:
                g_r = dev_bgi_orig.forecast_reason_bg(cand.get("reason"), "minGuardBG")
                guard = g_r * mgdl if g_r is not None else None
            if pred is None:
                p_r = dev_bgi_orig.forecast_reason_bg(cand.get("reason"), "minPredBG")
                pred = p_r * mgdl if p_r is not None else None

            bg = dev_bgi_orig.numeric(cand.get("bg"))
            tbg = dev_bgi_orig.numeric(cand.get("targetBG"))
            reason = str(cand.get("reason") or "").strip()

            best_info = {
                "timestamp": stamp.isoformat(),
                "hhmm": stamp.strftime("%H:%M"),
                "bg": bg / mgdl if bg is not None else None,
                "iob": iob_val,
                "cob": dev_bgi_orig.numeric(cand.get("COB")),
                "eventualBG": ev / mgdl if ev is not None else None,
                "minGuardBG": guard / mgdl if guard is not None else None,
                "minPredBG": pred / mgdl if pred is not None else None,
                "targetBG": tbg / mgdl if tbg is not None else None,
                "insulinReq": dev_bgi_orig.numeric(cand.get("insulinReq")),
                "rate": dev_bgi_orig.numeric(src_rate.get("rate")),
                "duration": dev_bgi_orig.numeric(src_rate.get("duration")),
                "units": dev_bgi_orig.numeric(src_smb.get("units")),
                "dev": dev_bgi_orig.reason_number(reason, "Dev"),
                "bgi": dev_bgi_orig.reason_number(reason, "BGI"),
                "reason": reason,
            }
    return best_info


def _save_24h_profile_basal(output_dir, end_date):
    profile_name = ""
    csv_path = os.path.join(output_dir, dev_bgi_orig.OUTPUT_CSV)
    if os.path.exists(csv_path):
        try:
            df_tmp = pd.read_csv(csv_path)
            if not df_tmp.empty and "profile" in df_tmp.columns:
                profs = df_tmp["profile"].dropna().astype(str).str.strip()
                profs = profs[profs != ""]
                if not profs.empty:
                    profile_name = str(profs.iloc[-1])
        except Exception:
            pass

    prof_docs, prof_times = dev_bgi_orig.fetch_profiles()
    if not prof_docs:
        return {}

    end_day = dev_bgi_orig.parse_day(end_date)
    sched = {}
    for h in range(24):
        h_ms = dev_bgi_orig.to_ms(end_day.replace(hour=h, minute=30, second=0, microsecond=0))
        val = dev_bgi_orig.scheduled_basal_at(h_ms, profile_name, 100.0, prof_docs, prof_times)
        if val is not None:
            sched[str(h)] = round(float(val), 4)

    with open(os.path.join(output_dir, "profile_basal_24h.json"), "w", encoding="utf-8") as f:
        json.dump(sched, f, ensure_ascii=False)
    return sched


def run_analysis(
    output_dir: str,
    start_date: str,
    end_date: str,
    start_hour: int,
    end_hour: int,
    ns_url: str = "",
    api_token: str = "",
    exclude_temp_target: bool = False,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    os.chdir(output_dir)

    for fname in (
        dev_bgi_orig.OUTPUT_PNG,
        dev_bgi_orig.OUTPUT_IOB_PNG,
        dev_bgi_orig.OUTPUT_CSV,
        dev_bgi_orig.OUTPUT_AVG_CSV,
        dev_bgi_orig.OUTPUT_IOB_CSV,
        dev_bgi_orig.OUTPUT_FORECAST_CSV,
        dev_bgi_orig.OUTPUT_FORECAST_AVG_CSV,
        "latest_status.json",
        "profile_basal_24h.json",
    ):
        fpath = os.path.join(output_dir, fname)
        if os.path.exists(fpath):
            try:
                os.remove(fpath)
            except OSError:
                pass

    if ns_url and ns_url.strip():
        dev_bgi_orig.NS_URL = ns_url.strip()

    token = (api_token or "").strip()
    dev_bgi_orig.API_TOKEN = token
    if token:
        dev_bgi_orig.session.headers["Authorization"] = "Bearer " + token
    else:
        dev_bgi_orig.session.headers.pop("Authorization", None)

    clean_start = start_date.strip().replace("-", ".")
    clean_end = end_date.strip().replace("-", ".")
    dev_bgi_orig.START_DATE = clean_start
    dev_bgi_orig.END_DATE = clean_end
    dev_bgi_orig.START_HOUR = int(start_hour)
    dev_bgi_orig.END_HOUR = int(end_hour)
    dev_bgi_orig.EXCLUDE_TEMP_TARGET = bool(exclude_temp_target)

    plt.close("all")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            dev_bgi_orig.main()

        try:
            latest = _fetch_latest_devicestatus(clean_start, clean_end, start_hour, end_hour)
            if latest:
                with open(os.path.join(output_dir, "latest_status.json"), "w", encoding="utf-8") as f:
                    json.dump(latest, f, ensure_ascii=False)
        except Exception:
            pass

        try:
            _save_24h_profile_basal(output_dir, clean_end)
        except Exception:
            pass

        target_mmol = float(getattr(dev_bgi_orig, "TARGET_MMOL", 5.5))
        advice_text = diag_advisor.build_advice(
            output_dir=output_dir,
            start_date=clean_start,
            end_date=clean_end,
            start_hour=int(start_hour),
            end_hour=int(end_hour),
            target_mmol=target_mmol,
        )
        basal_html = diag_advisor.build_basal_table_html(
            output_dir=output_dir,
            start_date=clean_start,
            end_date=clean_end,
            start_hour=int(start_hour),
            end_hour=int(end_hour),
        )
        main_png = os.path.join(output_dir, dev_bgi_orig.OUTPUT_PNG)
        iob_png = os.path.join(output_dir, dev_bgi_orig.OUTPUT_IOB_PNG)
        return json.dumps(
            {
                "ok": True,
                "log": buf.getvalue(),
                "advice": advice_text,
                "basal_html": basal_html,
                "main_png": main_png if os.path.exists(main_png) else "",
                "iob_png": iob_png if os.path.exists(iob_png) else "",
            },
            ensure_ascii=False,
        )
    except Exception:
        err_trace = traceback.format_exc()
        return json.dumps(
            {
                "ok": False,
                "log": buf.getvalue() + "\nHIBA:\n" + err_trace,
                "advice": "Hiba történt a lekérdezés közben:\n\n" + err_trace,
                "basal_html": "",
                "main_png": "",
                "iob_png": "",
            },
            ensure_ascii=False,
        )
