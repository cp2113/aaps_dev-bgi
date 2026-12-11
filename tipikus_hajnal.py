import re
import requests
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# BEÁLLÍTÁSOK
# =====================================================

BASE_URL = "https://muranyimate.10be.de/api/v1"

START = "2026-12-01 00:00"
END   = "2026-12-11 06:00"

TIMEZONE = "Europe/Budapest"

# =====================================================
# DÁTUM
# =====================================================

def to_ms(text):
    dt = pd.Timestamp(text, tz=TIMEZONE)
    return int(dt.timestamp() * 1000)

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
# LETÖLTŐ
# =====================================================

def get_json(endpoint):

    print(f"Letöltés: {endpoint}")

    response = requests.get(
        f"{BASE_URL}/{endpoint}",
        params={
            "find[date][$gte]": start_ms,
            "find[date][$lte]": end_ms
        },
        timeout=60
    )

    response.raise_for_status()

    return response.json()

# =====================================================
# PROFIL ELLENŐRZÉS
# =====================================================

def profile_is_clean(devicestatus):

    # profilePercentage

    profile_percentage = (
        devicestatus.get("profilePercentage")
    )

    if profile_percentage is not None:

        try:

            if abs(
                float(profile_percentage) - 100
            ) > 0.01:

                return False

        except:
            pass

    # sensitivityRatio

    sensitivity_ratio = (
        devicestatus.get(
            "sensitivityRatio"
        )
    )

    if sensitivity_ratio is not None:

        try:

            if abs(
                float(sensitivity_ratio) - 1.0
            ) > 0.001:

                return False

        except:
            pass

    # temporaryOverride

    if devicestatus.get(
        "temporaryOverride"
    ):

        return False

    return True

# =====================================================
# ADATOK LETÖLTÉSE
# =====================================================

entries = get_json(
    "entries.json"
)

treatments = get_json(
    "treatments.json"
)

profiles = requests.get(
    f"{BASE_URL}/profile.json",
    timeout=60
).json()

devicestatus = get_json(
    "devicestatus.json"
)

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

    local_time = (
        pd.Timestamp(
            timestamp,
            unit="ms",
            utc=True
        )
        .tz_convert(
            TIMEZONE
        )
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

    reason = enacted.get(
        "reason",
        ""
    )

    if bg is None:
        continue

    if iob is None:
        continue

    if cob is None:
        continue

    # COB=0

    if abs(float(cob)) > 0.0001:

        continue

    # PROFIL=100%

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

            "BG_mmol":
                float(bg) / 18.0,

            "IOB":
                float(iob),

            "DEV":
                float(dev),

            "DEV5":
                float(dev) / 6.0,

            "BGI":
                float(bgi)
        }
    )

df = pd.DataFrame(
    records
)

print(
    "Szűrés után:",
    len(df),
    "rekord"
)

# =====================================================
# 5 PERCES ÁTLAG
# =====================================================

df["slot"] = (
    df["timestamp"]
      .dt.floor("5min")
      .dt.strftime("%H:%M")
)

avg = (
    df.groupby("slot")
      .agg(
            {
                "BG_mmol": "mean",
                "IOB": "mean",
                "DEV5": "mean",
                "BGI": "mean"
            }
      )
      .reset_index()
)

print(
    "5 perces pontok:",
    len(avg)
)

# =====================================================
# SKÁLÁZÁS
# =====================================================

right_max = max(
    abs(avg["DEV5"].min()),
    abs(avg["DEV5"].max()),
    abs(avg["BGI"].min()),
    abs(avg["BGI"].max())
)

# =====================================================
# GRAFIKON
# =====================================================

fig, ax_left = plt.subplots(
    figsize=(16,8)
)

ax_right = ax_left.twinx()

x = range(len(avg))

# BG

ax_left.plot(
    x,
    avg["BG_mmol"],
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
    alpha=0.45,
    color="seagreen",
    label="DEV / 6"
)

# BGI

ax_right.plot(
    x,
    avg["BGI"],
    linewidth=2.5,
    color="purple",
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
    "BG (mmol/L) / IOB (U)"
)

ax_right.set_ylabel(
    "BGI és DEV/6 (mmol/L / 5 perc)"
)

ax_left.set_title(
    "Tipikus hajnal\n"
    "COB=0, profil=100%"
)

ax_left.grid(
    alpha=0.25
)

left_lines, left_names = (
    ax_left.get_legend_handles_labels()
)

right_lines, right_names = (
    ax_right.get_legend_handles_labels()
)

ax_left.legend(
    left_lines + right_lines,
    left_names + right_names,
    loc="upper right"
)

plt.tight_layout()

plt.savefig(
    "tipikus_hajnal_DEV6_BGI.png",
    dpi=300
)

plt.show()

print()
print("Mentve:")
print("tipikus_hajnal_DEV6_BGI.png")
