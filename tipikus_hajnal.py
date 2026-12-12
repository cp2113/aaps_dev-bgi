import re
import requests
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from zoneinfo import ZoneInfo

# =====================================================
# BEÁLLÍTÁSOK
# =====================================================

BASE_URL = "https://muranyimate.10be.de/api/v1"

START = "2026-12-12 00:00"
END   = "2026-12-12 06:00"

TIMEZONE = ZoneInfo("Europe/Budapest")

# =====================================================
# IDŐKONVERZIÓ
# =====================================================

def to_ms(text):
    dt = datetime.strptime(
        text,
        "%Y-%m-%d %H:%M"
    )

    dt = dt.replace(
        tzinfo=TIMEZONE
    )

    return int(
        dt.timestamp() * 1000
    )

start_ms = to_ms(START)
end_ms = to_ms(END)

# =====================================================
# REASON PARSER
# =====================================================

def get_reason_value(reason, key):

    if not reason:
        return None

    m = re.search(
        rf"{key}:\s*([+-]?\d+(?:[.,]\d+)?)",
        reason
    )

    if not m:
        return None

    return float(
        m.group(1).replace(",", ".")
    )

# =====================================================
# NIGHTSCOUT LETÖLTŐ
# =====================================================

def get_json(endpoint):

    print(f"Letöltés: {endpoint}")

    r = requests.get(
        f"{BASE_URL}/{endpoint}",
        params={
            "find[date][$gte]": start_ms,
            "find[date][$lte]": end_ms
        },
        timeout=60
    )

    r.raise_for_status()

    return r.json()

# =====================================================
# PROFIL SZŰRŐ
# =====================================================

def profile_is_clean(record):

    pp = record.get("profilePercentage")

    if pp is not None:

        try:
            if abs(float(pp) - 100) > 0.01:
                return False
        except:
            pass

    sr = record.get("sensitivityRatio")

    if sr is not None:

        try:
            if abs(float(sr) - 1.0) > 0.001:
                return False
        except:
            pass

    if record.get("temporaryOverride"):
        return False

    return True

# =====================================================
# ADATOK
# =====================================================

entries = get_json(
    "entries.json"
)

treatments = get_json(
    "treatments.json"
)

devicestatus = get_json(
    "devicestatus.json"
)

import json
print(json.dumps(devicestatus[0], indent=2))
quit()

print()
print("Letöltés kész")
print()

# =====================================================
# SZŰRÉS
# =====================================================

records = []

for d in devicestatus:

    timestamp = d.get("date")

    if timestamp is None:
        continue

    local_time = datetime.fromtimestamp(
        timestamp / 1000,
        tz=TIMEZONE
    )

    openaps = d.get(
        "openaps",
        {}
    )

    enacted = (
        openaps.get("enacted")
        or
        openaps.get("suggested")
    )

    if not enacted:
        continue

    bg = enacted.get("bg")
    iob = enacted.get("IOB")
    cob = enacted.get("COB")
    reason = enacted.get("reason", "")

    if bg is None:
        continue

    if iob is None:
        continue

    if cob is None:
        continue

    # COB = 0

    if abs(float(cob)) > 0.0001:
        continue

    # Profil = 100%

    if not profile_is_clean(d):
        continue

    dev = get_reason_value(
        reason,
        "Dev"
    )

    bgi = get_reason_value(
        reason,
        "BGI"
    )

    if dev is None:
        continue

    if bgi is None:
        continue

    records.append(
        {
            "timestamp": local_time,

            "slot":

            local_time.strftime(
                "%H:%M"
            ),

            "BG":

            float(bg) / 18.0,

            "IOB":

            float(iob),

            "DEV5":

            float(dev) / 6.0,

            "BGI":

            float(bgi)
        }
    )

df = pd.DataFrame(records)

print(
    "Szűrés után:",
    len(df),
    "rekord"
)

if len(df) == 0:

    print(
        "Nincs szűrés után adat!"
    )

    quit()

# =====================================================
# ÁTLAG
# =====================================================

avg = (
    df.groupby("slot")
      .agg(
          {
              "BG":"mean",
              "IOB":"mean",
              "DEV5":"mean",
              "BGI":"mean"
          }
      )
      .reset_index()
)

print(
    "5 perces pontok:",
    len(avg)
)

# =====================================================
# SKÁLA
# =====================================================

right_max = max(
    abs(avg["DEV5"].max()),
    abs(avg["DEV5"].min()),
    abs(avg["BGI"].max()),
    abs(avg["BGI"].min())
)

# =====================================================
# GRAFIKON
# =====================================================

fig, ax_left = plt.subplots(
    figsize=(16,8)
)

ax_right = ax_left.twinx()

x = range(
    len(avg)
)

# BG

ax_left.plot(
    x,
    avg["BG"],
    color="royalblue",
    linewidth=3,
    label="BG"
)

# IOB

ax_left.plot(
    x,
    avg["IOB"],
    color="deeppink",
    linewidth=2,
    label="IOB"
)

# DEV/6

ax_right.bar(
    x,
    avg["DEV5"],
    color="seagreen",
    alpha=0.4,
    label="DEV / 6"
)

# BGI

ax_right.plot(
    x,
    avg["BGI"],
    color="purple",
    linewidth=2.5,
    label="BGI"
)

ax_right.set_ylim(
    -right_max * 1.15,
     right_max * 1.15
)

tick_positions = list(
    range(
        0,
        len(avg),
        6
    )
)

ax_left.set_xticks(
    tick_positions
)

ax_left.set_xticklabels(
    avg["slot"].iloc[
        tick_positions
    ],
    rotation=45
)

ax_left.set_ylabel(
    "BG (mmol/L)  |  IOB (U)"
)

ax_right.set_ylabel(
    "DEV/6 és BGI"
)

ax_left.set_title(
    "Tipikus hajnal\nCOB=0, profil=100%"
)

ax_left.grid(
    alpha=0.25
)

l1,n1 = (
    ax_left.get_legend_handles_labels()
)

l2,n2 = (
    ax_right.get_legend_handles_labels()
)

ax_left.legend(
    l1+l2,
    n1+n2,
    loc="upper right"
)

plt.tight_layout()

outfile = "tipikus_hajnal_DEV6_BGI.png"

plt.savefig(
    outfile,
    dpi=300
)

print()
print(
    "Mentve:",
    outfile
)
