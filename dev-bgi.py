"""Nightscout hajnali BG/IOB/DEV/BGI elemzés. Python 3.9+.
Telepítés: pip install requests pandas matplotlib
Futtatás: python tipikus_hajnal.py
"""
import os
import re
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ===================== BEÁLLÍTÁSOK =====================
NS_URL = 'https://muranyimate.10be.de'  # Nightscout cím, /api/v1 nélkül
API_TOKEN = os.getenv('NS_API_TOKEN', '')  # privát NS esetén token környezeti változó
START_DATE = '2026.12.02'  # beleértve
END_DATE = '2026.12.12'    # beleértve
TIMEZONE = 'Europe/Budapest'
START_HOUR = 0
END_HOUR = 24            # már nem tartozik bele
SLOT_MINUTES = 5
GAP_BREAK_MINUTES = 15   # ennél nagyobb időrésnél megszakítjuk a vonalakat
PAGE_SIZE = 500
OUTPUT_PNG = 'tipikus_hajnal_DEV6_BGI.png'
OUTPUT_CSV = 'szurt_hajnali_adatok.csv'
OUTPUT_AVG_CSV = 'otperces_atlagok.csv'
# ======================================================

TZ = ZoneInfo(TIMEZONE)
session = requests.Session()
if API_TOKEN:
    session.headers['Authorization'] = 'Bearer ' + API_TOKEN


def parse_day(value):
    return datetime.strptime(value, '%Y.%m.%d').replace(tzinfo=TZ)


def to_ms(value):
    return int(value.timestamp() * 1000)


def fetch(endpoint, field, lo, hi):

    from datetime import timezone, timedelta
    from collections import Counter

    url = NS_URL.rstrip("/") + "/api/v1/" + endpoint + ".json"

    def to_iso(ms):
        return datetime.fromtimestamp(
            ms / 1000,
            timezone.utc
        ).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def from_iso(value):
        try:
            return int(
                datetime.fromisoformat(
                    str(value).replace("Z", "+00:00")
                ).timestamp() * 1000
            )
        except (ValueError, TypeError):
            return None

    result = []
    seen = set()
    daily_counts = Counter()

    start_local = datetime.fromtimestamp(lo / 1000, TZ)
    end_local = datetime.fromtimestamp(hi / 1000, TZ)

    day = start_local.replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    print(f"\nNapi letöltés: {endpoint}")

    while day < end_local:

        next_day = day + timedelta(days=1)

        day_start = max(lo, to_ms(day))
        day_end = min(hi, to_ms(next_day))

        upper = day_end
        day_count = 0
        pages = 0

        while upper > day_start:

            params = {
                "find[created_at][$gte]": to_iso(day_start),
                "find[created_at][$lt]": to_iso(upper),
                "sort[created_at]": -1,
                "count": PAGE_SIZE
            }

            response = session.get(
                url,
                params=params,
                timeout=90
            )

            response.raise_for_status()

            batch = response.json()

            if not isinstance(batch, list):
                raise ValueError(
                    f"{endpoint}: hibás Nightscout válasz"
                )

            if not batch:
                break

            timestamps = []

            for item in batch:

                created_ms = from_iso(
                    item.get("created_at")
                )

                if created_ms is None:
                    continue

                if not day_start <= created_ms < upper:
                    continue

                timestamps.append(created_ms)

                measured_ms = numeric(item.get("date"))

                # Ha van mérési idő, annak is a teljes
                # lekérdezési intervallumba kell esnie.
                if measured_ms is not None:
                    if not lo <= measured_ms < hi:
                        continue

                key = str(
                    item.get("_id")
                    or item.get("identifier")
                    or (item.get("created_at"), repr(item))
                )

                if key in seen:
                    continue

                seen.add(key)
                result.append(item)
                day_count += 1

            if not timestamps:
                raise RuntimeError(
                    f"{endpoint}: a lapozás nem halad "
                    f"({day:%Y-%m-%d})"
                )

            oldest = min(timestamps)

            if oldest >= upper:
                raise RuntimeError(
                    f"{endpoint}: hibás lapozási időbélyeg"
                )

            # A következő lekérdezés a legrégebbi
            # visszakapott rekord előtt folytatódik.
            upper = oldest

            pages += 1

            if pages > 2000:
                raise RuntimeError(
                    f"{endpoint}: túl sok lekérdezési oldal"
                )

        daily_counts[day.strftime("%Y-%m-%d")] = day_count

        print(
            f"  {day:%Y-%m-%d}: "
            f"{day_count} rekord"
        )

        day = next_day

    print("-" * 40)
    print(f"{endpoint}: összesen {len(result)} rekord\n")

    return result


def reason_number(reason, name):
    match = re.search(r'\b' + re.escape(name) + r'\s*:\s*([+-]?\d+(?:[.,]\d+)?)',
                      reason or '', re.IGNORECASE)
    return float(match.group(1).replace(',', '.')) if match else None


def numeric(value):
    try:
        x = float(str(value).replace(',', '.'))
        return x if np.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def build_switches(treatments):
    events = []
    for t in treatments:
        if t.get('eventType') != 'Profile Switch':
            continue
        stamp = numeric(t.get('date'))
        pct = numeric(t.get('percentage'))
        if stamp is None or pct is None:
            continue
        events.append((int(stamp), pct, numeric(t.get('duration')) or 0,
                       t.get('profile') or t.get('originalProfileName') or ''))
    events.sort(key=lambda e: e[0])
    return events


def active_profile(ms, events, times):
    """Időben legutóbbi profilváltás; lejárt ideiglenes módosítás után
    a legutóbbi állandó profilra áll vissza. Ismeretlen előzmény: kizárás.
    """
    i = bisect_right(times, ms) - 1
    if i < 0:
        return None
    event = events[i]
    if event[2] > 0 and ms >= event[0] + event[2] * 60000:
        for j in range(i - 1, -1, -1):
            if events[j][2] == 0:
                return events[j]
        return None
    return event


def collect_non100_spans(devices, events, times, lo, hi, tz, start_hour, end_hour, slot_minutes):
    """Összegyűjti azokat az időszakokat (órában), ahol a profil nem 100%-os."""
    non100_slots = set()
    for d in devices:
        ms = numeric(d.get('date'))
        if ms is None or not (lo <= ms < hi):
            continue
        stamp = datetime.fromtimestamp(ms / 1000, tz)
        if not (start_hour <= stamp.hour < end_hour):
            continue
        profile = active_profile(ms, events, times)
        if profile is not None and abs(profile[1] - 100) > 0.01:
            slot = stamp.hour * 60 + (stamp.minute // slot_minutes) * slot_minutes
            non100_slots.add(slot)

    if not non100_slots:
        return []

    sorted_slots = sorted(non100_slots)
    spans = []
    span_start = sorted_slots[0]
    span_end = span_start + slot_minutes

    for slot in sorted_slots[1:]:
        if slot <= span_end + slot_minutes:
            span_end = max(span_end, slot + slot_minutes)
        else:
            spans.append((span_start / 60.0, span_end / 60.0))
            span_start = slot
            span_end = slot + slot_minutes

    spans.append((span_start / 60.0, span_end / 60.0))
    return spans


def insert_gap_breaks(avg_df, value_cols, max_gap_minutes):
    """Ha két pont között max_gap_minutes-nél nagyobb a rés, NaN sort szúr be."""
    if avg_df.empty or len(avg_df) < 2:
        return avg_df.copy()

    rows = []
    records = avg_df.to_dict('records')
    for idx, rec in enumerate(records):
        if idx > 0:
            prev_slot = records[idx - 1]['slot']
            curr_slot = rec['slot']
            if (curr_slot - prev_slot) > max_gap_minutes:
                nan_row = {'slot': prev_slot + SLOT_MINUTES}
                for col in value_cols:
                    nan_row[col] = np.nan
                rows.append(nan_row)
        rows.append(rec)

    return pd.DataFrame(rows)


def main():
    start = parse_day(START_DATE)
    end = parse_day(END_DATE) + timedelta(days=1)
    if end <= start:
        raise ValueError('A záródátum nem lehet korábbi a kezdődátumnál.')
    lo, hi = to_ms(start), to_ms(end)
    # A korábbi profilváltások szükségesek a tartomány eleji profil állapotához.
    history_lo = to_ms(start - timedelta(days=90))
    print('Lekérdezés:', START_DATE, '-', END_DATE, TIMEZONE)
    entries = fetch('entries', 'created_at', lo, hi)
    treatments = fetch('treatments', 'created_at', history_lo, hi)
    profiles = []
    devices = fetch('devicestatus', 'created_at', lo, hi)
    from collections import Counter as _Counter
    daily = _Counter(datetime.fromtimestamp(float(d['date'])/1000, TZ).strftime('%Y-%m-%d') for d in devices if numeric(d.get('date')) is not None)
    print('Letöltött devicestatus naponta:', dict(sorted(daily.items())))
    print('Profildefiníciók:', len(profiles), '| SGV rekordok:', len(entries))

    events = build_switches(treatments)
    times = [e[0] for e in events]
    non100_spans = collect_non100_spans(
        devices, events, times, lo, hi, TZ, START_HOUR, END_HOUR, SLOT_MINUTES
    )

    stats = Counter()
    kept = []
    for d in devices:
        ms = numeric(d.get('date'))
        if ms is None or not (lo <= ms < hi):
            continue
        stamp = datetime.fromtimestamp(ms / 1000, TZ)
        if not (START_HOUR <= stamp.hour < END_HOUR):
            continue
        stats['hajnali'] += 1
        oa = d.get('openaps') or {}
        # Elsődlegesen enacted; ha ott nincs teljes adat, suggested.
        candidates = [oa.get('enacted'), oa.get('suggested')]
        payload = None
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            if all(candidate.get(k) is not None for k in ('bg', 'IOB', 'COB')) and \
               reason_number(candidate.get('reason'), 'Dev') is not None and \
               reason_number(candidate.get('reason'), 'BGI') is not None:
                payload = candidate
                break
        if payload is None:
            stats['hianyzo_mezo'] += 1
            continue
        cob = numeric(payload.get('COB'))
        if cob is None or abs(cob) > 1e-8:
            stats['COB_nem_nulla'] += 1
            continue
        profile = active_profile(ms, events, times)
        if profile is None:
            stats['ismeretlen_profil'] += 1
            continue
        if abs(profile[1] - 100) > 0.01:
            stats['profil_szazalek_modositott'] += 1
            continue
        # Csak a kifejezetten naplózott százalékos profilváltást szűrjük.
        # sensitivityRatio NEM profil-százalék, lehet dinamikus ISF is.
        bg, iob = numeric(payload['bg']), numeric(payload['IOB'])
        dev = reason_number(payload.get('reason'), 'Dev')
        bgi_reason = reason_number(payload.get('reason'), 'BGI')
        iob_detail = oa.get('iob') or {}
        activity = numeric(iob_detail.get('activity'))
        variable_sens = numeric(payload.get('variable_sens'))
        # activity: inzulinegység/perc; ISF: mg/dL/E; 5 perc -> mmol/L
        bgi_calculated = (-activity * variable_sens * 5 / 18.0
                          if activity is not None and variable_sens is not None else None)
        # Csak ellenőrzött számításhoz szükséges mezőkkel számolunk;
        # hiány esetén a reason kerekített értékére állunk vissza.
        bgi = bgi_calculated if bgi_calculated is not None else bgi_reason
        if None in (bg, iob, dev, bgi):
            stats['hianyzo_mezo'] += 1
            continue
        kept.append({'timestamp': stamp.isoformat(), 'date': stamp.date().isoformat(),
                     'slot': stamp.hour * 60 + stamp.minute // SLOT_MINUTES * SLOT_MINUTES,
                     'BG': bg / 18.0, 'IOB': iob, 'DEV': dev,
                     'DEV5': dev / 6.0, 'BGI': bgi, 'negative_bgi': -bgi,
                     'BGI_reason': bgi_reason, 'BGI_calculated': bgi_calculated,
                     'activity': activity, 'variable_sens': variable_sens,
                     'COB': cob, 'profile': profile[3], 'profile_pct': profile[1]})
        stats['megtartott'] += 1
    print('Szűrés:', dict(stats))
    if not kept:
        print('Nincs megfelelő adat. Ellenőrizd az időszakot és a profilváltásokat.')
        return
    df = pd.DataFrame(kept).sort_values('timestamp')
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    # Először nap + 5 perces időablak, utána a napok azonos súllyal átlagolva.
    columns = ['BG', 'IOB', 'DEV5', 'BGI', 'negative_bgi', 'BGI_reason', 'BGI_calculated']
    daily = df.groupby(['date', 'slot'], as_index=False)[columns].mean()
    avg = daily.groupby('slot', as_index=False)[columns].mean().sort_values('slot')
    counts = daily.groupby('slot').size().rename('napok_szama')
    avg = avg.join(counts, on='slot')
    avg['ido'] = avg['slot'].map(lambda m: f'{int(m)//60:02d}:{int(m)%60:02d}')
    avg.to_csv(OUTPUT_AVG_CSV, index=False, encoding='utf-8-sig')

    plot_df = insert_gap_breaks(avg, ['BG', 'IOB', 'DEV5', 'negative_bgi'], GAP_BREAK_MINUTES)

    fig, left = plt.subplots(figsize=(16, 7))
    right = left.twinx()
    x = plot_df['slot'] / 60

    for idx, (span_start, span_end) in enumerate(non100_spans):
        left.axvspan(
            span_start, span_end,
            color='lightgray', alpha=0.35, zorder=0,
            label='kizárva: profil ≠ 100%' if idx == 0 else '_nolegend_'
        )

    right.bar(x, plot_df['DEV5'], width=SLOT_MINUTES / 60 * .82,
              color='#76ad93', edgecolor='#52695d', alpha=.65, label='DEV / 6', zorder=1)
    left.plot(x, plot_df['BG'], color='royalblue', lw=2.8, label='BG', zorder=3)
    left.plot(x, plot_df['IOB'], color='deeppink', lw=2.5, label='IOB', zorder=3)
    right.plot(x, plot_df['negative_bgi'], color='purple', lw=2.6, label='-BGI', zorder=4)
    left.axhline(0, color='gray', lw=0.9, ls='--', alpha=0.6, zorder=2)
    left.axhline(5.5, color='royalblue', lw=0.9, ls='--', alpha=0.35, zorder=2)

    left.set_xlim(START_HOUR - .05, END_HOUR + .05)
    left.set_xticks(np.arange(START_HOUR, END_HOUR + .01, .5))
    left.set_xticklabels([f'{int(h):02d}:{int(round((h%1)*60)):02d}'
                          for h in np.arange(START_HOUR, END_HOUR + .01, .5)], rotation=45)
    left.set_ylabel('BG (mmol/L) / IOB (E)')
    right.set_ylabel('DEV/6 és -BGI (mmol/L / 5 perc)')

    raw_left_lo = min(-.4, float(avg['IOB'].min()) - .3)
    raw_left_hi = max(8.0, float(avg['BG'].max()) + .5)
    left_abs = max(abs(raw_left_lo), abs(raw_left_hi))
    left.set_ylim(-left_abs, left_abs)

    bound = max(.1, float(avg[['DEV5', 'negative_bgi']].abs().max().max()) * 1.15)
    right.set_ylim(-bound, bound)

    left.grid(alpha=.17)
    a, al = left.get_legend_handles_labels()
    b, bl = right.get_legend_handles_labels()
    left.legend(
        a + b, al + bl,
        loc='lower center',
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(a + b),
        frameon=True,
        fontsize=9
    )
    left.set_title(
        f'Tipikus hajnal | {START_DATE} - {END_DATE} | COB=0, profil 100%\n'
        f'{len(df)} rekord, {df.date.nunique()} nap, {len(avg)} ötperces pont',
        pad=38
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Mentve:', OUTPUT_PNG, OUTPUT_CSV, OUTPUT_AVG_CSV)


if __name__ == '__main__':
    main()
