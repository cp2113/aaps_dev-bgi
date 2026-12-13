import contextlib
import io
import json
import os
import traceback

import matplotlib.pyplot as plt
import dev_bgi_orig
import diag_advisor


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
        advice_text = diag_advisor.build_advice(
            output_dir=output_dir,
            start_date=clean_start,
            end_date=clean_end,
            start_hour=int(start_hour),
            end_hour=int(end_hour),
            target_mmol=float(getattr(dev_bgi_orig, "TARGET_MMOL", 5.5)),
        )
        main_png = os.path.join(output_dir, dev_bgi_orig.OUTPUT_PNG)
        iob_png = os.path.join(output_dir, dev_bgi_orig.OUTPUT_IOB_PNG)
        return json.dumps(
            {
                "ok": True,
                "log": buf.getvalue(),
                "advice": advice_text,
                "main_png": main_png if os.path.exists(main_png) else "",
                "iob_png": iob_png if os.path.exists(iob_png) else "",
            },
            ensure_ascii=False,
        )
    except Exception:
        return json.dumps(
            {
                "ok": False,
                "log": buf.getvalue() + "\nHIBA:\n" + traceback.format_exc(),
                "advice": "Hiba miatt nem készült elemzés — ellenőrizd a Konzol fület.",
                "main_png": "",
                "iob_png": "",
            },
            ensure_ascii=False,
        )
