"""Nightscout BG/IOB/DEV/BGI + IOB/BAZ/TBR komponens diagnosztika. Python 3.9+.
Telepítés: pip install requests pandas numpy matplotlib
Futtatás: python dev-bgi.py
"""
import math
import os
import re
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ===================== BEÁLLÍTÁSOK =====================
NS_URL = 'https://muranyimate.10be.de'
API_TOKEN = os.getenv('NS_API_TOKEN', '')
START_DATE = '2026.12.21'    # beleértve
END_DATE = '2026.12.21'      # beleértve
TIMEZONE = 'Europe/Budapest'
START_HOUR = 0
END_HOUR = 24                # már nem tartozik bele
SLOT_MINUTES = 5
GAP_BREAK_MINUTES = 15
PAGE_SIZE = 500
AGG_MODE = 'median'  # 'median' vagy 'mean'
MIN_DAYS = None
TARGET_MMOL = 5.5

# ÚJ beállítások:
FETCH_ENTRIES = True        # True: valós 5 perces CGM delta az entries.json-ból
DEV_SOURCE = 'entries'      # 'entries' (valós delta - BGI) vagy 'reason' (AAPS Dev / 6)
DEV_SMOOTH_SLOTS = 3        # 1 = nyers 5 perces, 3 = 15 perces résmentes simítás az entries-DEV-re
EXCLUDE_TEMP_TARGET = False # True: kizárja azokat a pontokat, ahol |TT - TARGET_MMOL| > TT_IGNORE_TOLERANCE_MMOL
TT_IGNORE_TOLERANCE_MMOL = 0.5  # Ennél kisebb TT eltérés (pl. 5,4 a 5,5 helyett) nem számít valódi TT-nek
SHOW_BASAL_VS_TBR = True    # True: profile.json + TBR összevetés a diagnosztikai ábrán és CSV-ben

IOB_MODE = 'loop'  # Csak loop támogatott; 'history' még nem rekonstruált!
SHOW_IOB_DIAGNOSTICS = True
OUTPUT_PNG = 'tipikus_hajnal_DEV6_BGI.png'
OUTPUT_CSV = 'szurt_hajnali_adatok.csv'
OUTPUT_AVG_CSV = 'otperces_atlagok.csv'
OUTPUT_IOB_CSV = 'iob_komponensek.csv'
OUTPUT_IOB_PNG = 'iob_komponensek.png'
OUTPUT_FORECAST_CSV = 'aaps_elorejelzesek_nyers.csv'
OUTPUT_FORECAST_AVG_CSV = 'aaps_elorejelzesek_otperces.csv'
# ======================================================

MGDL_TO_MMOLL = 18.0182
TZ = ZoneInfo(TIMEZONE)
session = requests.Session()
if API_TOKEN:
    session.headers['Authorization'] = 'Bearer ' + API_TOKEN


def parse_day(value):
    return datetime.strptime(value, '%Y.%m.%d').replace(tzinfo=TZ)


def to_ms(value):
    return int(value.timestamp() * 1000)


def from_iso(value):
    try:
        return int(datetime.fromisoformat(str(value).replace('Z', '+00:00')).timestamp() * 1000)
    except (ValueError, TypeError):
        return None


def to_iso(value):
    return datetime.fromtimestamp(value / 1000, timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def numeric(value):
    try:
        x = float(str(value).replace(',', '.'))
        return x if np.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def fetch(endpoint, lo, hi):
    url = NS_URL.rstrip('/') + '/api/v1/' + endpoint + '.json'
    result, seen = [], set()
    use_epoch_date = (endpoint == 'entries')
    start_local = datetime.fromtimestamp(lo / 1000, TZ)
    end_local = datetime.fromtimestamp(hi / 1000, TZ)
    day = start_local.replace(hour=0, minute=0, second=0, microsecond=0)
    print(f'\nNapi letöltés: {endpoint}')
    while day < end_local:
        next_day = day + timedelta(days=1)
        day_start = max(lo, to_ms(day))
        day_end = min(hi, to_ms(next_day))
        upper, day_count, pages = day_end, 0, 0
        while upper > day_start:
            if use_epoch_date:
                params = {'find[date][$gte]': day_start,
                          'find[date][$lt]': upper,
                          'sort[date]': -1, 'count': PAGE_SIZE}
            else:
                params = {'find[created_at][$gte]': to_iso(day_start),
                          'find[created_at][$lt]': to_iso(upper),
                          'sort[created_at]': -1, 'count': PAGE_SIZE}
            response = session.get(url, params=params, timeout=90)
            response.raise_for_status()
            batch = response.json()
            if not isinstance(batch, list):
                raise ValueError(f'{endpoint}: hibás Nightscout válasz')
            if not batch:
                break
            timestamps = []
            for item in batch:
                if use_epoch_date:
                    entry_ms = numeric(item.get('date')) or from_iso(item.get('dateString')) or from_iso(item.get('created_at'))
                    if entry_ms is None or not day_start <= entry_ms < upper:
                        continue
                    timestamps.append(int(entry_ms))
                    if item.get('type') not in (None, 'sgv') or numeric(item.get('sgv')) is None:
                        continue
                else:
                    created_ms = from_iso(item.get('created_at'))
                    if created_ms is None or not day_start <= created_ms < upper:
                        continue
                    timestamps.append(created_ms)
                    measured_ms = numeric(item.get('date'))
                    if measured_ms is not None and not (lo <= measured_ms < hi):
                        continue
                key = str(item.get('_id') or item.get('identifier') or (item.get('date') or item.get('created_at'), repr(item)))
                if key not in seen:
                    seen.add(key)
                    result.append(item)
                    day_count += 1
            if not timestamps:
                raise RuntimeError(f'{endpoint}: a lapozás nem halad ({day:%Y-%m-%d})')
            oldest = min(timestamps)
            if oldest >= upper:
                raise RuntimeError(f'{endpoint}: hibás lapozási időbélyeg')
            upper = oldest
            pages += 1
            if pages > 2000:
                raise RuntimeError(f'{endpoint}: túl sok lekérdezési oldal')
        print(f' {day:%Y-%m-%d}: {day_count} rekord')
        day = next_day
    print(f'{endpoint}: összesen {len(result)} rekord\n')
    return result


def fetch_profiles():
    url = NS_URL.rstrip('/') + '/api/v1/profile.json'
    try:
        response = session.get(url, params={'count': 100}, timeout=60)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list):
            return [], []
    except Exception as exc:
        print(f'Figyelem: profile.json letöltése sikertelen ({exc}), BAZ görbe kihagyva.')
        return [], []
    docs = []
    for doc in data:
        if not isinstance(doc, dict) or not isinstance(doc.get('store'), dict):
            continue
        stamp = (from_iso(doc.get('startDate')) or numeric(doc.get('mills'))
                 or from_iso(doc.get('created_at')) or 0)
        docs.append((int(stamp), doc.get('defaultProfile') or '', doc.get('store')))
    docs.sort(key=lambda x: x[0])
    return docs, [d[0] for d in docs]


def profile_time_to_sec(item):
    sec = numeric(item.get('timeAsSeconds'))
    if sec is not None:
        return int(sec)
    tstr = str(item.get('time') or '00:00')
    parts = tstr.split(':')
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60
    except (ValueError, IndexError):
        return 0


def scheduled_basal_at(ms, profile_name, profile_pct, prof_docs, prof_times):
    if not prof_docs:
        return None
    idx = bisect_right(prof_times, ms) - 1
    if idx < 0:
        idx = 0
    _, default_name, store = prof_docs[idx]
    prof = store.get(profile_name) or store.get(default_name)
    if not isinstance(prof, dict) and store:
        prof = next(iter(store.values()))
    if not isinstance(prof, dict):
        return None
    basal_list = prof.get('basal')
    if not isinstance(basal_list, list) or not basal_list:
        return None
    tz_name = prof.get('timezone')
    try:
        ptz = ZoneInfo(tz_name) if tz_name else TZ
    except Exception:
        ptz = TZ
    local_dt = datetime.fromtimestamp(ms / 1000, ptz)
    sec = local_dt.hour * 3600 + local_dt.minute * 60 + local_dt.second
    blocks = sorted(((profile_time_to_sec(b), numeric(b.get('value'))) for b in basal_list), key=lambda x: x[0])
    chosen = None
    for b_sec, val in blocks:
        if b_sec <= sec and val is not None:
            chosen = val
    if chosen is None:
        chosen = blocks[0][1]
    if chosen is None:
        return None
    pct = profile_pct if profile_pct is not None else 100.0
    return chosen * (pct / 100.0)


def reason_number(reason, name):
    match = re.search(r'\b' + re.escape(name) + r'\s*:\s*([+-]?\d+(?:[.,]\d+)?)',
                      reason or '', re.IGNORECASE)
    return float(match.group(1).replace(',', '.')) if match else None


def forecast_reason_bg(reason, name):
    """A reason gyakran 'minGuardBG 6,4' formatumu, kettospont nelkul."""
    match = re.search(r'\b' + re.escape(name) + r'\s*:?\s*([+-]?\d+(?:[.,]\d+)?)',
                      reason or '', re.IGNORECASE)
    return float(match.group(1).replace(',', '.')) if match else None


def build_switches(treatments):
    events = []
    for t in treatments:
        if t.get('eventType') != 'Profile Switch':
            continue
        stamp = numeric(t.get('date')) or numeric(t.get('mills')) or from_iso(t.get('created_at'))
        pct = numeric(t.get('percentage'))
        if stamp is None or pct is None:
            continue
        events.append((int(stamp), pct, numeric(t.get('duration')) or 0,
                       t.get('profile') or t.get('originalProfileName') or ''))
    return sorted(events, key=lambda e: e[0])


def active_profile(ms, events, times):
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


def build_temp_targets(treatments):
    events = []
    for t in treatments:
        if t.get('eventType') != 'Temporary Target':
            continue
        stamp = numeric(t.get('date')) or numeric(t.get('mills')) or from_iso(t.get('created_at'))
        if stamp is None:
            continue
        dur = numeric(t.get('duration')) or 0.0
        top = numeric(t.get('targetTop'))
        bottom = numeric(t.get('targetBottom'))
        vals = [v for v in (top, bottom) if v is not None]
        if dur <= 0:
            events.append((int(stamp), 0.0, None))
            continue
        if not vals:
            continue
        mid = sum(vals) / len(vals)
        units = str(t.get('units') or '').lower()
        if not units.startswith('mmol') and mid >= 25.0:
            mid /= MGDL_TO_MMOLL
        events.append((int(stamp), dur, mid))
    events.sort(key=lambda e: e[0])
    return events, [e[0] for e in events]


def active_temp_target(ms, tt_events, tt_times):
    i = bisect_right(tt_times, ms) - 1
    if i < 0:
        return None
    stamp, dur, mid = tt_events[i]
    if dur <= 0 or mid is None or ms >= stamp + dur * 60000:
        return None
    return mid


def is_significant_tt(tt_val):
    return tt_val is not None and abs(tt_val - TARGET_MMOL) > TT_IGNORE_TOLERANCE_MMOL


def build_temp_basals(treatments):
    events = []
    for t in treatments:
        if t.get('eventType') != 'Temp Basal':
            continue
        stamp = numeric(t.get('date')) or numeric(t.get('mills')) or from_iso(t.get('created_at'))
        if stamp is None:
            continue
        dur = numeric(t.get('duration')) or 0.0
        rate = numeric(t.get('absolute'))
        if rate is None:
            rate = numeric(t.get('rate'))
        events.append((int(stamp), dur, rate))
    events.sort(key=lambda e: e[0])
    return events, [e[0] for e in events]


def active_tbr_rate(ms, tb_events, tb_times, scheduled_baz):
    i = bisect_right(tb_times, ms) - 1
    if i < 0:
        return scheduled_baz
    stamp, dur, rate = tb_events[i]
    if dur <= 0 or rate is None or ms >= stamp + dur * 60000:
        return scheduled_baz
    return rate


def build_bolus_slots(treatments, lo, hi):
    """5 perces slotonkenti osszesitett bolus/SMB (E) diaghoz."""
    rows = []
    for t in treatments:
        ins = numeric(t.get('insulin'))
        if ins is None or ins <= 0:
            continue
        stamp = numeric(t.get('date')) or numeric(t.get('mills')) or from_iso(t.get('created_at'))
        if stamp is None or not lo <= stamp < hi:
            continue
        dt = datetime.fromtimestamp(stamp / 1000, TZ)
        if not START_HOUR <= dt.hour < END_HOUR:
            continue
        slot = dt.hour * 60 + dt.minute // SLOT_MINUTES * SLOT_MINUTES
        rows.append({'date': dt.date().isoformat(), 'slot': slot, 'insulin': ins})
    if not rows:
        return {}
    bdf = pd.DataFrame(rows).groupby(['date', 'slot'], as_index=False)['insulin'].sum()
    return {(r['date'], int(r['slot'])): float(r['insulin']) for _, r in bdf.iterrows()}


def build_entries_delta_map(entries):
    """5 perces CGM delta (mmol/L / 5 perc) az entries.json-ból."""
    if not entries:
        return {}
    rows = []
    for item in entries:
        sgv = numeric(item.get('sgv'))
        ms = numeric(item.get('date')) or from_iso(item.get('dateString')) or from_iso(item.get('created_at'))
        if sgv is None or ms is None:
            continue
        dt = datetime.fromtimestamp(ms / 1000, TZ)
        slot = dt.hour * 60 + dt.minute // SLOT_MINUTES * SLOT_MINUTES
        rows.append({'date': dt.date().isoformat(), 'slot': slot, 'bg_mmol': sgv / MGDL_TO_MMOLL})
    if not rows:
        return {}
    edf = (pd.DataFrame(rows)
           .groupby(['date', 'slot'], as_index=False)['bg_mmol'].median()
           .sort_values(['date', 'slot']))
    delta_map = {}
    for _, grp in edf.groupby('date', sort=False):
        slots = grp['slot'].to_numpy()
        vals = grp['bg_mmol'].to_numpy()
        for idx in range(1, len(slots)):
            diff_min = int(slots[idx] - slots[idx - 1])
            if 0 < diff_min <= GAP_BREAK_MINUTES:
                delta_map[(grp['date'].iloc[idx], int(slots[idx]))] = float((vals[idx] - vals[idx - 1]) / (diff_min / SLOT_MINUTES))
    return delta_map


def smooth_series_within_gaps(df, col, window):
    if window <= 1 or df.empty:
        return df[col].copy()
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, grp in df.groupby('date', sort=False):
        seg_id = (grp['slot'].diff().fillna(SLOT_MINUTES) > GAP_BREAK_MINUTES).cumsum()
        for _, seg in grp.groupby(seg_id, sort=False):
            out.loc[seg.index] = seg[col].rolling(window=window, center=True, min_periods=1).mean()
    return out


def slots_to_spans(slots, slot_minutes):
    if not slots:
        return []
    sorted_slots = sorted(slots)
    spans = []
    start = sorted_slots[0]
    end = start + slot_minutes
    for slot in sorted_slots[1:]:
        if slot <= end:
            end = max(end, slot + slot_minutes)
        else:
            spans.append((start / 60, end / 60))
            start, end = slot, slot + slot_minutes
    spans.append((start / 60, end / 60))
    return spans


def collect_non100_spans(devices, events, times, lo, hi):
    slots = set()
    for d in devices:
        t = numeric(d.get('date'))
        if t is None or not lo <= t < hi:
            continue
        stamp = datetime.fromtimestamp(t / 1000, TZ)
        if not START_HOUR <= stamp.hour < END_HOUR:
            continue
        p = active_profile(t, events, times)
        if p is not None and abs(p[1] - 100) > .01:
            slots.add(stamp.hour * 60 + stamp.minute // SLOT_MINUTES * SLOT_MINUTES)
    return slots_to_spans(slots, SLOT_MINUTES)


def collect_tt_spans(devices, tt_events, tt_times, lo, hi):
    slots = set()
    for d in devices:
        t = numeric(d.get('date'))
        if t is None or not lo <= t < hi:
            continue
        stamp = datetime.fromtimestamp(t / 1000, TZ)
        if not START_HOUR <= stamp.hour < END_HOUR:
            continue
        if is_significant_tt(active_temp_target(t, tt_events, tt_times)):
            slots.add(stamp.hour * 60 + stamp.minute // SLOT_MINUTES * SLOT_MINUTES)
    return slots_to_spans(slots, SLOT_MINUTES)


def insert_gap_breaks(frame, value_cols):
    if frame.empty or len(frame) < 2:
        return frame.copy()
    rows, records = [], frame.to_dict('records')
    for idx, rec in enumerate(records):
        if idx > 0 and rec['slot'] - records[idx - 1]['slot'] > GAP_BREAK_MINUTES:
            blank = {'slot': records[idx - 1]['slot'] + SLOT_MINUTES}
            blank.update({col: np.nan for col in value_cols})
            rows.append(blank)
        rows.append(rec)
    return pd.DataFrame(rows)


def print_baz_isf_summary(avg, dev_col, has_baz):
    sub = avg[[dev_col, 'negative_bgi']].dropna()
    if len(sub) < 8:
        return
    x = sub['negative_bgi'].to_numpy(dtype=float)
    y = sub[dev_col].to_numpy(dtype=float)
    x_std = float(np.std(x))
    print('\n--- BAZ vs. ISF diagnosztikai összefoglaló ---')
    print(f'Pontok: {len(sub)} | átlag {dev_col}: {np.mean(y):+.3f} mmol/L/5p | átlag -BGI: {np.mean(x):+.3f} mmol/L/5p')
    if x_std < 0.03:
        print('A -BGI szórása túl kicsi ebben az ablakban (< 0,03), így BAZ és ISF meredekség itt nem választható szét stabilan.')
    else:
        slope, intercept = np.polyfit(x, y, 1)
        print(f'Lineáris becslés ({dev_col} ≈ tengelymetszet + meredekség * (-BGI)):')
        print(f'  • Tengelymetszet (BGI=0 melletti 5p eltolódás -> BAZ-hiba jele): {intercept:+.3f} mmol/L/5p ({intercept * 12:+.2f} mmol/L/óra)')
        print(f'  • Meredekség (BGI-vel arányos rész -> ISF-hiba aránya):         {slope:+.2f} ({slope * 100:+.0f}%)')
        if 'variable_sens' in avg.columns and avg['variable_sens'].notna().any():
            med_isf = float(avg['variable_sens'].median()) / MGDL_TO_MMOLL
            if med_isf > 0.1:
                est_dbaz = intercept * 12.0 / med_isf
                print(f'  • Becsült BAZ-korrekció medián VSENS ({med_isf:.2f} mmol/L/E) mellett: {est_dbaz:+.2f} U/h')
    if has_baz and avg['BAZ'].notna().any() and avg['TBR'].notna().any():
        mean_baz = float(avg['BAZ'].mean())
        mean_tbr = float(avg['TBR'].mean())
        print(f'  • Átlagos profil BAZ: {mean_baz:.2f} U/h | tényleges átlag TBR: {mean_tbr:.2f} U/h (eltérés: {mean_tbr - mean_baz:+.2f} U/h)')
    print('----------------------------------------------\n')


def main():
    if AGG_MODE not in ('median', 'mean'):
        raise ValueError("AGG_MODE csak 'median' vagy 'mean' lehet")
    if IOB_MODE != 'loop':
        raise ValueError("A History IOB még nincs rekonstruálva. Egyelőre IOB_MODE = 'loop'.")
    if DEV_SOURCE not in ('entries', 'reason'):
        raise ValueError("DEV_SOURCE csak 'entries' vagy 'reason' lehet.")
    if not (0 <= START_HOUR < END_HOUR <= 24):
        raise ValueError('Az óratartomány 0 és 24 közé essen.')
    start = parse_day(START_DATE)
    end = parse_day(END_DATE) + timedelta(days=1)
    if end <= start:
        raise ValueError('Hibás dátumtartomány.')
    lo, hi = to_ms(start), to_ms(end)
    history_lo = to_ms(start - timedelta(days=90))
    entry_lo = lo - SLOT_MINUTES * 60000 * 4  # előző slotok a 00:00 delta-hoz
    print('Lekérdezés:', START_DATE, '-', END_DATE, TIMEZONE)
    entries = fetch('entries', entry_lo, hi) if FETCH_ENTRIES else []
    treatments = fetch('treatments', history_lo, hi)
    devices = fetch('devicestatus', lo, hi)
    prof_docs, prof_times = fetch_profiles() if SHOW_BASAL_VS_TBR else ([], [])

    raw_daily = Counter(datetime.fromtimestamp(float(d['date']) / 1000, TZ).strftime('%Y-%m-%d')
                        for d in devices if numeric(d.get('date')) is not None)
    print('Letöltött devicestatus naponta:', dict(sorted(raw_daily.items())))
    if FETCH_ENTRIES:
        print('SGV rekordok:', len(entries))

    events = build_switches(treatments)
    times = [e[0] for e in events]
    tt_events, tt_times = build_temp_targets(treatments)
    tb_events, tb_times = build_temp_basals(treatments)
    bolus_map = build_bolus_slots(treatments, lo, hi) if SHOW_BASAL_VS_TBR else {}
    entries_delta_map = build_entries_delta_map(entries) if FETCH_ENTRIES else {}

    stats = Counter()
    kept = []
    forecasts = []  # Teljes, COB- es profilszures NELKULI elorejelzesi adatok
    for d in devices:
        t = numeric(d.get('date'))
        if t is None or not lo <= t < hi:
            continue
        stamp = datetime.fromtimestamp(t / 1000, TZ)
        if not START_HOUR <= stamp.hour < END_HOUR:
            continue
        stats['vizsgalt'] += 1
        oa = d.get('openaps') or {}
        tt_val = active_temp_target(t, tt_events, tt_times)
        # FUGGETLEN felső panel: az osszes elerheto elorejelzest begyujtjuk
        # meg a COB- es profilvizsgalat ELŐTT. Suggested az elsődleges.
        forecast_payload = None
        for candidate in (oa.get('suggested'), oa.get('enacted')):
            if not isinstance(candidate, dict):
                continue
            ev = numeric(candidate.get('eventualBG'))
            guard = numeric(candidate.get('minGuardBG'))
            pred = numeric(candidate.get('minPredBG'))
            if guard is None:
                guard = forecast_reason_bg(candidate.get('reason'), 'minGuardBG')
                if guard is not None:
                    guard *= MGDL_TO_MMOLL  # reason mmol/L, belsoen mg/dL
            if pred is None:
                pred = forecast_reason_bg(candidate.get('reason'), 'minPredBG')
                if pred is not None:
                    pred *= MGDL_TO_MMOLL
            req = numeric(candidate.get('insulinReq'))
            tbg = numeric(candidate.get('targetBG'))
            if any(v is not None for v in (ev, guard, pred, req)):
                forecast_payload = (ev, guard, pred, req, tbg)
                break
        if forecast_payload is not None:
            ev, guard, pred, req, tbg = forecast_payload
            forecasts.append({
                'timestamp': stamp.isoformat(), 'date': stamp.date().isoformat(),
                'slot': stamp.hour * 60 + stamp.minute // SLOT_MINUTES * SLOT_MINUTES,
                'eventualBG': ev / MGDL_TO_MMOLL if ev is not None else np.nan,
                'minGuardBG': guard / MGDL_TO_MMOLL if guard is not None else np.nan,
                'minPredBG': pred / MGDL_TO_MMOLL if pred is not None else np.nan,
                'insulinReq': req if req is not None else np.nan,
                'targetBG': (tbg / MGDL_TO_MMOLL if tbg is not None else (tt_val if tt_val is not None else TARGET_MMOL)),
            })
        payload = None
        for candidate in (oa.get('enacted'), oa.get('suggested')):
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
        profile = active_profile(t, events, times)
        if profile is None:
            stats['ismeretlen_profil'] += 1
            continue
        if abs(profile[1] - 100) > .01:
            stats['profil_szazalek_modositott'] += 1
            continue
        if EXCLUDE_TEMP_TARGET and is_significant_tt(tt_val):
            stats['temp_target_aktiv'] += 1
            continue
        bg, iob = numeric(payload['bg']), numeric(payload['IOB'])
        dev = reason_number(payload.get('reason'), 'Dev')
        bgi_reason = reason_number(payload.get('reason'), 'BGI')
        iob_detail = oa.get('iob') if isinstance(oa.get('iob'), dict) else {}
        activity = numeric(iob_detail.get('activity'))
        variable_sens = numeric(payload.get('variable_sens'))
        bgi_calculated = (-activity * variable_sens * 5 / MGDL_TO_MMOLL
                          if activity is not None and variable_sens is not None else None)
        bgi = bgi_calculated if bgi_calculated is not None else bgi_reason
        if None in (bg, iob, dev, bgi):
            stats['hianyzo_mezo'] += 1
            continue

        date_str = stamp.date().isoformat()
        slot = stamp.hour * 60 + stamp.minute // SLOT_MINUTES * SLOT_MINUTES
        delta_entries = entries_delta_map.get((date_str, slot))
        dev_entries = (delta_entries - bgi) if delta_entries is not None else None

        baz = scheduled_basal_at(t, profile[3], profile[1], prof_docs, prof_times) if SHOW_BASAL_VS_TBR else None
        tbr = active_tbr_rate(t, tb_events, tb_times, baz) if SHOW_BASAL_VS_TBR else None
        bolus_slot = bolus_map.get((date_str, slot), 0.0) if SHOW_BASAL_VS_TBR else np.nan

        loop_iob_detail = numeric(iob_detail.get('iob'))
        basal_iob = numeric(iob_detail.get('basaliob'))
        bolus_iob = loop_iob_detail - basal_iob if None not in (loop_iob_detail, basal_iob) else None
        ratio = numeric(payload.get('sensitivityRatio'))
        kept.append({'timestamp': stamp.isoformat(), 'date': date_str, 'slot': slot,
                     'BG': bg / MGDL_TO_MMOLL, 'IOB': iob, 'DEV': dev,
                     'DEV5': dev / 6.0,
                     'delta_entries': delta_entries,
                     'DEV_entries': dev_entries,
                     'BGI': bgi, 'negative_bgi': -bgi,
                     'BGI_reason': bgi_reason, 'BGI_calculated': bgi_calculated,
                     'activity': activity, 'variable_sens': variable_sens,
                     'COB': cob, 'profile': profile[3], 'profile_pct': profile[1],
                     'temp_target': tt_val,
                     'BAZ': baz, 'TBR': tbr, 'bolus_slot': bolus_slot,
                     'IOB_loop_detail': loop_iob_detail, 'IOB_basal': basal_iob,
                     'IOB_bolus_residual': bolus_iob, 'sensitivityRatio': ratio,
                     'IOB_payload_minus_detail': iob - loop_iob_detail if loop_iob_detail is not None else None})
        stats['megtartott'] += 1
    print('Szűrés:', dict(stats))
    if not kept:
        print('Nincs megfelelő adat.')
        return

    df = pd.DataFrame(kept).sort_values('timestamp').reset_index(drop=True)
    # Napi 5 perces slotonkenti aggregacio elott simitjuk az entries DEV-et (slotonkent elobb)
    has_entries_dev = df['DEV_entries'].notna().any()
    use_entries_dev = (DEV_SOURCE == 'entries' and has_entries_dev)
    if DEV_SOURCE == 'entries' and not has_entries_dev:
        print('Figyelem: nincs entries-alapú DEV (pl. FETCH_ENTRIES=False vagy üres entries), visszaállok reason Dev/6-ra.')

    columns = ['BG', 'IOB', 'DEV5', 'DEV_entries', 'BGI', 'negative_bgi',
               'BGI_reason', 'BGI_calculated', 'variable_sens', 'BAZ', 'TBR']
    daily = df.groupby(['date', 'slot'], as_index=False)[columns].agg(AGG_MODE).sort_values(['date', 'slot'])
    daily['DEV_entries_smooth'] = smooth_series_within_gaps(daily, 'DEV_entries', DEV_SMOOTH_SLOTS)
    daily['DEV_plot'] = daily['DEV_entries_smooth'] if use_entries_dev else daily['DEV5']

    # Nyers df-be is beírjuk a használt simított értéket a CSV-hez
    df = df.merge(daily[['date', 'slot', 'DEV_entries_smooth', 'DEV_plot']], on=['date', 'slot'], how='left')
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

    total_days = df['date'].nunique()
    min_days = (1 if total_days == 1 else
                max(1, min(int(MIN_DAYS), total_days)) if MIN_DAYS is not None else
                max(2, math.ceil(total_days * .35)))

    agg_cols = columns + ['DEV_entries_smooth', 'DEV_plot']
    counts = daily.groupby('slot').size().rename('napok_szama').reset_index()
    avg_all = (daily.groupby('slot', as_index=False)[agg_cols].agg(AGG_MODE)
               .sort_values('slot').merge(counts, on='slot', how='left'))
    avg_all['ido'] = avg_all['slot'].map(lambda m: f'{int(m)//60:02d}:{int(m)%60:02d}')
    avg_all['megtartva_szurovel'] = avg_all['napok_szama'] >= min_days
    avg_all.to_csv(OUTPUT_AVG_CSV, index=False, encoding='utf-8-sig')
    avg = avg_all[avg_all['napok_szama'] >= min_days].copy()
    if avg.empty:
        print('Figyelem: nincs elég nap egy slotban, küszöb visszaáll 1-re.')
        min_days = 1
        avg = avg_all.copy()

    plot_df = insert_gap_breaks(avg, ['BG', 'IOB', 'DEV5', 'DEV_entries', 'DEV_entries_smooth', 'DEV_plot', 'negative_bgi'])

    forecast_cols = ['eventualBG', 'minGuardBG', 'minPredBG', 'insulinReq', 'targetBG']
    forecast_raw = pd.DataFrame(forecasts, columns=['timestamp', 'date', 'slot'] + forecast_cols)
    forecast_raw.to_csv(OUTPUT_FORECAST_CSV, index=False, encoding='utf-8-sig')
    if not forecast_raw.empty:
        forecast_daily = forecast_raw.groupby(['date', 'slot'], as_index=False)[forecast_cols].agg(AGG_MODE)
        forecast_avg = forecast_daily.groupby('slot', as_index=False)[forecast_cols].agg(AGG_MODE)
        forecast_counts = forecast_daily.groupby('slot').size().rename('napok_szama').reset_index()
        forecast_avg = forecast_avg.merge(forecast_counts, on='slot', how='left').sort_values('slot')
        forecast_avg['ido'] = forecast_avg['slot'].map(lambda m: f'{int(m)//60:02d}:{int(m)%60:02d}')
    else:
        forecast_avg = pd.DataFrame(columns=['slot'] + forecast_cols + ['napok_szama', 'ido'])
    forecast_avg.to_csv(OUTPUT_FORECAST_AVG_CSV, index=False, encoding='utf-8-sig')
    forecast_plot = insert_gap_breaks(forecast_avg, forecast_cols)

    if total_days > 1:
        fig, (forecast_ax, left, count_ax) = plt.subplots(
            3, 1, figsize=(16, 14.0), sharex=True,
            gridspec_kw={'height_ratios': [4.3, 5.2, 1.0]})
    else:
        fig, (forecast_ax, left) = plt.subplots(
            2, 1, figsize=(16, 11.6), sharex=True,
            gridspec_kw={'height_ratios': [4.3, 5.2]})
        count_ax = None

    # Felső panel: szűretlen előrejelzések + aktív célvonal
    forecast_right = forecast_ax.twinx()
    fx = pd.to_numeric(forecast_plot['slot'], errors='coerce') / 60.0
    for col, color, name in (
        ('eventualBG', 'royalblue', 'eventualBG'),
        ('minGuardBG', 'darkorange', 'minGuardBG'),
        ('minPredBG', 'seagreen', 'minPredBG'),
    ):
        forecast_ax.plot(fx, pd.to_numeric(forecast_plot[col], errors='coerce'),
                         color=color, lw=2, label=name)
    forecast_ax.step(fx, pd.to_numeric(forecast_plot['targetBG'], errors='coerce'),
                     where='post', color='gray', lw=1.4, ls=':', alpha=.85, label='aktív cél (targetBG)')
    forecast_right.plot(fx, pd.to_numeric(forecast_plot['insulinReq'], errors='coerce'),
                        color='crimson', lw=2, label='insulinReq')
    forecast_ax.axhline(4.0, color='crimson', ls='--', lw=1.1, alpha=.65, label='4,0 mmol/L')
    forecast_ax.axhline(TARGET_MMOL, color='royalblue', ls='--', lw=1.1, alpha=.55, label=f'{TARGET_MMOL:g} mmol/L')
    forecast_ax.set_ylabel('Előrejelzett BG (mmol/L)')
    forecast_right.set_ylabel('insulinReq (E)')
    forecast_ax.grid(alpha=.17)
    fl, fn = forecast_ax.get_legend_handles_labels()
    fr, frn = forecast_right.get_legend_handles_labels()
    n_rows_f = max(1, math.ceil(len(fl + fr) / 4))
    forecast_ax.legend(fl + fr, fn + frn, bbox_to_anchor=(0.0, 1.02),
                       loc='lower left', ncol=4, frameon=True, fontsize=9)
    forecast_ax.set_title('AAPS előrejelzések (COB- és profilszűrés nélkül)',
                          pad=10 + 18 * n_rows_f, fontsize=12)

    right = left.twinx()
    x = plot_df['slot'] / 60
    if total_days == 1:
        spans = collect_non100_spans(devices, events, times, lo, hi)
        for idx, (a, b) in enumerate(spans):
            left.axvspan(a, b, color='lightgray', alpha=.35, zorder=0,
                         label='kizárva: profil ≠ 100%' if idx == 0 else '_nolegend_')
        tt_spans = collect_tt_spans(devices, tt_events, tt_times, lo, hi)
        for idx, (a, b) in enumerate(tt_spans):
            left.axvspan(a, b, color='gold', alpha=.20, zorder=0,
                         label=('kizárva: Temp Target' if EXCLUDE_TEMP_TARGET else 'Temp Target aktív')
                         if idx == 0 else '_nolegend_')
    else:
        valid_slots = set(avg['slot'].astype(int))
        low_slots = [s for s in range(START_HOUR * 60, END_HOUR * 60, SLOT_MINUTES) if s not in valid_slots]
        for idx, (a, b) in enumerate(slots_to_spans(low_slots, SLOT_MINUTES)):
            left.axvspan(a, b, color='lightgray', alpha=.25, zorder=0,
                         label=f'kizárva (< {min_days} nap)' if idx == 0 else '_nolegend_')

    dev_label = (f'DEV_5p (entries, {DEV_SMOOTH_SLOTS * SLOT_MINUTES}p)' if use_entries_dev and DEV_SMOOTH_SLOTS > 1
                 else 'DEV_5p (entries)' if use_entries_dev
                 else 'DEV / 6 (reason)')
    dev_vals = pd.to_numeric(plot_df['DEV_plot'], errors='coerce')
    pos_mask = dev_vals >= 0
    neg_mask = dev_vals < 0
    bar_w = SLOT_MINUTES / 60 * .82
    if pos_mask.any():
        right.bar(x[pos_mask], dev_vals[pos_mask], width=bar_w,
                  color='#55a868', edgecolor='#387547', alpha=.65,
                  label=f'{dev_label} (+)', zorder=1)
    if neg_mask.any():
        right.bar(x[neg_mask], dev_vals[neg_mask], width=bar_w,
                  color='#d95f5f', edgecolor='#9c3b3b', alpha=.65,
                  label=f'{dev_label} (-)', zorder=1)
    left.plot(x, plot_df['BG'], color='royalblue', lw=2.8, label='BG', zorder=3)
    left.plot(x, plot_df['IOB'], color='deeppink', lw=2.5, label='IOB', zorder=3)
    right.plot(x, plot_df['negative_bgi'], color='purple', lw=2.6, label='-BGI', zorder=4)
    left.axhline(0, color='gray', lw=.9, ls='--', alpha=.6, zorder=2)
    left.axhline(TARGET_MMOL, color='royalblue', lw=.9, ls='--', alpha=.35, zorder=2)
    left.axhline(4.0, color='crimson', lw=1, ls='--', alpha=.55, zorder=2)
    left.axhline(10.0, color='darkorange', lw=1, ls='--', alpha=.55, zorder=2)
    left.set_ylabel('BG (mmol/L) / IOB (E)')
    right.set_ylabel('DEV és -BGI (mmol/L / 5 perc)')
    raw_lo = min(-.4, float(avg['IOB'].min()) - .3)
    raw_hi = max(8, float(avg['BG'].max()) + .5)
    bound_left = max(abs(raw_lo), abs(raw_hi))
    left.set_ylim(-bound_left, bound_left)
    bound = max(.1, float(avg[['DEV_plot', 'negative_bgi']].abs().max().max()) * 1.15)
    right.set_ylim(-bound, bound)
    left.grid(alpha=.17)
    ticks = np.arange(START_HOUR, END_HOUR + .01, .5)
    labels = [f'{int(h):02d}:{int(round((h % 1) * 60)):02d}' for h in ticks]

    if count_ax is not None:
        left.tick_params(labelbottom=False)
        for ok, color, text in ((True, 'steelblue', f'felhasznált (≥ {min_days} nap)'),
                                (False, 'silver', f'kizárt (< {min_days} nap)')):
            subset = avg_all[(avg_all['napok_szama'] >= min_days) == ok]
            if not subset.empty:
                count_ax.bar(subset['slot'] / 60, subset['napok_szama'],
                             width=SLOT_MINUTES / 60 * .82, color=color, alpha=.75, label=text)
        if not forecast_avg.empty:
            count_ax.plot(forecast_avg['slot'] / 60.0,
                          forecast_avg['napok_szama'],
                          color='darkorange', lw=2.0, marker=None,
                          label='felső grafikon: összes nap', zorder=5)
        count_ax.axhline(min_days, color='crimson', lw=1, ls='--', alpha=.75,
                         label=f'alsó küszöb: {min_days} nap')
        count_ax.set_ylabel('Napok (db)')
        count_ax.set_ylim(0, max(total_days,
                                float(forecast_avg['napok_szama'].max()) if not forecast_avg.empty else 0) + .8)
        count_ax.grid(alpha=.17)
        count_ax.legend(loc='upper right', fontsize=8, ncol=2)
        axis_for_x = count_ax
    else:
        axis_for_x = left

    axis_for_x.set_xlim(START_HOUR - .05, END_HOUR + .05)
    axis_for_x.set_xticks(ticks)
    axis_for_x.set_xticklabels(labels, rotation=45)
    a, al = left.get_legend_handles_labels()
    b, bl = right.get_legend_handles_labels()
    n_rows_l = max(1, math.ceil(len(a + b) / 4))
    left.legend(a + b, al + bl, bbox_to_anchor=(0.0, 1.02),
                loc='lower left', ncol=4, frameon=True, fontsize=8.5)
    agg_label = 'medián' if AGG_MODE == 'median' else 'átlag'
    filter_info = f', min. {min_days} nap/pont' if total_days > 1 else ''
    tt_info = ', TT kizárva' if EXCLUDE_TEMP_TARGET else ''
    left.set_title(f'Tipikus profil ({agg_label}) | {START_DATE} - {END_DATE} | COB=0, profil 100%{tt_info}{filter_info}\n'
                   f'{len(df)} rekord, {total_days} nap, {len(avg)}/{len(avg_all)} ötperces pont | DEV forrás: {dev_label}',
                   pad=10 + 17 * n_rows_l, fontsize=11)
    fig.subplots_adjust(top=.90, bottom=.10, hspace=.48 if total_days == 1 else .52)
    fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Mentve:', OUTPUT_PNG, OUTPUT_CSV, OUTPUT_AVG_CSV,
          OUTPUT_FORECAST_CSV, OUTPUT_FORECAST_AVG_CSV)

    # Konzolos BAZ vs ISF összefoglaló
    print_baz_isf_summary(avg, 'DEV_plot', SHOW_BASAL_VS_TBR)

    # IOB + BAZ/TBR diagnosztika
    iob_cols = ['IOB', 'IOB_loop_detail', 'IOB_basal', 'IOB_bolus_residual',
                'sensitivityRatio', 'IOB_payload_minus_detail', 'BAZ', 'TBR']
    diag_daily = df.groupby(['date', 'slot'], as_index=False)[iob_cols].agg(AGG_MODE)
    diag = diag_daily.groupby('slot', as_index=False)[iob_cols].agg(AGG_MODE)
    diag = diag.merge(counts, on='slot', how='left')
    diag['megtartva_szurovel'] = diag['napok_szama'] >= min_days
    diag.to_csv(OUTPUT_IOB_CSV, index=False, encoding='utf-8-sig')
    pairs = df['IOB_payload_minus_detail'].dropna()
    print('IOB összehasonlítható párok:', len(pairs),
          '| max. abs eltérés (E):', round(float(pairs.abs().max()), 6) if len(pairs) else 'nincs adat')

    if SHOW_IOB_DIAGNOSTICS:
        show = diag[diag['megtartva_szurovel']].copy()
        if not show.empty:
            plot = insert_gap_breaks(show, ['IOB', 'IOB_basal', 'IOB_bolus_residual', 'sensitivityRatio', 'BAZ', 'TBR'])
            xx = plot['slot'] / 60
            has_basal_panel = SHOW_BASAL_VS_TBR and plot['BAZ'].notna().any()
            if has_basal_panel:
                fig, (top, mid, bottom) = plt.subplots(3, 1, figsize=(15, 10.5), sharex=True,
                                                       gridspec_kw={'height_ratios': [2.2, 2.0, 1.3]})
            else:
                fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
                mid = None

            top.plot(xx, plot['IOB'], label='Loop IOB (E)', lw=2.3)
            top.plot(xx, plot['IOB_basal'], label='Bázis IOB (E)', lw=2)
            top.plot(xx, plot['IOB_bolus_residual'], label='Maradék: teljes − bázis (E)', lw=2)
            top.axhline(0, color='gray', ls='--', lw=.8)
            top.set_ylabel('IOB (E)')
            top.legend(loc='upper left')
            top.grid(alpha=.2)

            if mid is not None:
                mid.step(xx, plot['TBR'], where='post', color='deepskyblue', lw=2.2, label='TBR (U/h)')
                mid.step(xx, plot['BAZ'], where='post', color='navy', lw=1.6, ls='--', label='Profil BAZ (U/h)')
                mid.fill_between(xx, plot['BAZ'], plot['TBR'], step='post',
                                 where=(plot['TBR'] >= plot['BAZ']), color='deepskyblue', alpha=.22, interpolate=False)
                mid.fill_between(xx, plot['BAZ'], plot['TBR'], step='post',
                                 where=(plot['TBR'] < plot['BAZ']), color='crimson', alpha=.18, interpolate=False)
                if total_days == 1 and bolus_map:
                    day_str = df['date'].iloc[0]
                    bs = [(sl / 60, amt) for (d_k, sl), amt in sorted(bolus_map.items())
                          if d_k == day_str and sl in set(show['slot'].astype(int))]
                    if bs:
                        bx, by = zip(*bs)
                        mid.scatter(bx, [0.05] * len(bx), s=[max(25, v * 90) for v in by],
                                    color='royalblue', marker='^', zorder=5, label='Bólus / SMB')
                mid.set_ylabel('Bázis / TBR (U/h)')
                mid.set_ylim(bottom=0)
                mid.legend(loc='upper left')
                mid.grid(alpha=.2)

            bottom.plot(xx, plot['sensitivityRatio'], color='darkorange', label='sensitivityRatio')
            bottom.axhline(1, color='gray', ls='--', lw=.8)
            bottom.set_ylabel('sensitivityRatio')
            bottom.set_xlim(START_HOUR - .05, END_HOUR + .05)
            bottom.set_xticks(ticks)
            bottom.set_xticklabels(labels, rotation=45)
            bottom.grid(alpha=.2)
            bottom.legend(loc='upper left')
            fig.suptitle(f'IOB, BAZ/TBR és Autosens diagnosztika | {START_DATE} - {END_DATE}\n'
                         'Nem History Browser IOB-rekonstrukció')
            fig.tight_layout()
            fig.savefig(OUTPUT_IOB_PNG, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print('Mentve:', OUTPUT_IOB_CSV, OUTPUT_IOB_PNG)


if __name__ == '__main__':
    main()
