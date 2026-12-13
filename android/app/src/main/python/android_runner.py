import contextlib
import io
import json
import os
import traceback

import matplotlib.pyplot as plt
import dev_bgi_orig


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

    dev_bgi_orig.START_DATE = start_date.strip().replace("-", ".")
    dev_bgi_orig.END_DATE = end_date.strip().replace("-", ".")
    dev_bgi_orig.START_HOUR = int(start_hour)
    dev_bgi_orig.END_HOUR = int(end_hour)
    dev_bgi_orig.EXCLUDE_TEMP_TARGET = bool(exclude_temp_target)

    plt.close("all")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            dev_bgi_orig.main()
        main_png = os.path.join(output_dir, dev_bgi_orig.OUTPUT_PNG)
        iob_png = os.path.join(output_dir, dev_bgi_orig.OUTPUT_IOB_PNG)
        return json.dumps(
            {
                "ok": True,
                "log": buf.getvalue(),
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
                "main_png": "",
                "iob_png": "",
            },
            ensure_ascii=False,
        )
