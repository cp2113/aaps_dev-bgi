"""Nightscout BG/IOB/DEV/BGI + IOB-komponens diagnosztika. Python 3.9+.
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
START_DATE = '2026.12.13'
END_DATE = '2026.12.13'
TIMEZONE = 'Europe/Budapest'
START_HOUR = 0
END_HOUR = 11
SLOT_MINUTES = 5
GAP_BREAK_MINUTES = 15
PAGE_SIZE = 500
AGG_MODE = 'median'  # 'median' vagy 'mean'
MIN_DAYS = None
TARGET_MMOL = 5.5
FETCH_ENTRIES = False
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
                created_ms = from_iso(item.get('created_at'))
                if created_ms is None or not day_start <= created_ms < upper:
                    continue
                timestamps.append(created_ms)
                measured_ms = numeric(item.get('date'))
                if measured_ms is not None and not (lo <= measured_ms < hi):
                    continue
                key = str(item.get('_id') or item.get('identifier') or (item.get('created_at'), repr(item)))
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


def main():
    if AGG_MODE not in ('median', 'mean'):
        raise ValueError("AGG_MODE csak 'median' vagy 'mean' lehet")
    if IOB_MODE != 'loop':
        raise ValueError("A History IOB még nincs rekonstruálva. Egyelőre IOB_MODE = 'loop'.")
    if not (0 <= START_HOUR < END_HOUR <= 24):
        raise ValueError('Az óratartomány 0 és 24 közé essen.')
    start = parse_day(START_DATE)
    end = parse_day(END_DATE) + timedelta(days=1)
    if end <= start:
        raise ValueError('Hibás dátumtartomány.')
    lo, hi = to_ms(start), to_ms(end)
    history_lo = to_ms(start - timedelta(days=90))
    print('Lekérdezés:', START_DATE, '-', END_DATE, TIMEZONE)
    entries = fetch('entries', lo, hi) if FETCH_ENTRIES else []
    treatments = fetch('treatments', history_lo, hi)
    devices = fetch('devicestatus', lo, hi)
    raw_daily = Counter(datetime.fromtimestamp(float(d['date']) / 1000, TZ).strftime('%Y-%m-%d')
                        for d in devices if numeric(d.get('date')) is not None)
    print('Letöltött devicestatus naponta:', dict(sorted(raw_daily.items())))
    if FETCH_ENTRIES:
        print('SGV rekordok:', len(entries))
    events = build_switches(treatments)
    times = [e[0] for e in events]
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
            if any(v is not None for v in (ev, guard, pred, req)):
                forecast_payload = (ev, guard, pred, req)
                break
        if forecast_payload is not None:
            ev, guard, pred, req = forecast_payload
            forecasts.append({
                'timestamp': stamp.isoformat(), 'date': stamp.date().isoformat(),
                'slot': stamp.hour * 60 + stamp.minute // SLOT_MINUTES * SLOT_MINUTES,
                'eventualBG': ev / MGDL_TO_MMOLL if ev is not None else np.nan,
                'minGuardBG': guard / MGDL_TO_MMOLL if guard is not None else np.nan,
                'minPredBG': pred / MGDL_TO_MMOLL if pred is not None else np.nan,
                'insulinReq': req if req is not None else np.nan,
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
        # ÚJ: IOB-komponensek, kizárólag diagnosztikai célra.
        loop_iob_detail = numeric(iob_detail.get('iob'))
        basal_iob = numeric(iob_detail.get('basaliob'))
        bolus_iob = loop_iob_detail - basal_iob if None not in (loop_iob_detail, basal_iob) else None
        ratio = numeric(payload.get('sensitivityRatio'))
        kept.append({'timestamp': stamp.isoformat(), 'date': stamp.date().isoformat(),
                     'slot': stamp.hour * 60 + stamp.minute // SLOT_MINUTES * SLOT_MINUTES,
                     'BG': bg / MGDL_TO_MMOLL, 'IOB': iob, 'DEV': dev,
                     'DEV5': dev / 6.0, 'BGI': bgi, 'negative_bgi': -bgi,
                     'BGI_reason': bgi_reason, 'BGI_calculated': bgi_calculated,
                     'activity': activity, 'variable_sens': variable_sens,
                     'COB': cob, 'profile': profile[3], 'profile_pct': profile[1],
                     'IOB_loop_detail': loop_iob_detail, 'IOB_basal': basal_iob,
                     'IOB_bolus_residual': bolus_iob, 'sensitivityRatio': ratio,
                     'IOB_payload_minus_detail': iob - loop_iob_detail if loop_iob_detail is not None else None})
        stats['megtartott'] += 1
    print('Szűrés:', dict(stats))
    if not kept:
        print('Nincs megfelelő adat.')
        return
    df = pd.DataFrame(kept).sort_values('timestamp')
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    total_days = df['date'].nunique()
    min_days = (1 if total_days == 1 else
                max(1, min(int(MIN_DAYS), total_days)) if MIN_DAYS is not None else
                max(2, math.ceil(total_days * .35)))
    columns = ['BG', 'IOB', 'DEV5', 'BGI', 'negative_bgi', 'BGI_reason', 'BGI_calculated']
    daily = df.groupby(['date', 'slot'], as_index=False)[columns].agg(AGG_MODE)
    counts = daily.groupby('slot').size().rename('napok_szama').reset_index()
    avg_all = (daily.groupby('slot', as_index=False)[columns].agg(AGG_MODE)
               .sort_values('slot').merge(counts, on='slot', how='left'))
    avg_all['ido'] = avg_all['slot'].map(lambda m: f'{int(m)//60:02d}:{int(m)%60:02d}')
    avg_all['megtartva_szurovel'] = avg_all['napok_szama'] >= min_days
    avg_all.to_csv(OUTPUT_AVG_CSV, index=False, encoding='utf-8-sig')
    avg = avg_all[avg_all['napok_szama'] >= min_days].copy()
    if avg.empty:
        print('Figyelem: nincs elég nap egy slotban, küszöb visszaáll 1-re.')
        min_days = 1
        avg = avg_all.copy()
    plot_df = insert_gap_breaks(avg, ['BG', 'IOB', 'DEV5', 'negative_bgi'])

    forecast_cols = ['eventualBG', 'minGuardBG', 'minPredBG', 'insulinReq']
    forecast_raw = pd.DataFrame(forecasts, columns=['timestamp', 'date', 'slot'] + forecast_cols)
    forecast_raw.to_csv(OUTPUT_FORECAST_CSV, index=False, encoding='utf-8-sig')
    if not forecast_raw.empty:
        # Eloszor egy napon belul, utana napok kozott aggregalunk.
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
            3, 1, figsize=(16, 12.8), sharex=True,
            gridspec_kw={'height_ratios': [4.3, 5.2, 1.0], 'hspace': .30})
    else:
        fig, (forecast_ax, left) = plt.subplots(
            2, 1, figsize=(16, 10.5), sharex=True,
            gridspec_kw={'height_ratios': [4.3, 5.2], 'hspace': .35})
        count_ax = None

    # Felso panel: szuretlen, kulon Y tengelyekkel.
    forecast_right = forecast_ax.twinx()
    fx = pd.to_numeric(forecast_plot['slot'], errors='coerce') / 60.0
    for col, color, name in (
        ('eventualBG', 'royalblue', 'eventualBG'),
        ('minGuardBG', 'darkorange', 'minGuardBG'),
        ('minPredBG', 'seagreen', 'minPredBG'),
    ):
        forecast_ax.plot(fx, pd.to_numeric(forecast_plot[col], errors='coerce'),
                         color=color, lw=2, label=name)
    forecast_right.plot(fx, pd.to_numeric(forecast_plot['insulinReq'], errors='coerce'),
                        color='crimson', lw=2, label='insulinReq')
    forecast_ax.axhline(4.0, color='crimson', ls='--', lw=1.1, alpha=.65, label='4,0 mmol/L')
    forecast_ax.axhline(5.5, color='royalblue', ls='--', lw=1.1, alpha=.55, label='5,5 mmol/L')
    forecast_ax.set_ylabel('Elorejelzett BG (mmol/L)')
    forecast_right.set_ylabel('insulinReq (E)')
    forecast_ax.grid(alpha=.17)
    fl, fn = forecast_ax.get_legend_handles_labels()
    fr, frn = forecast_right.get_legend_handles_labels()
    forecast_ax.legend(fl + fr, fn + frn, loc='upper left', ncol=4, fontsize=9)
    forecast_ax.set_title('AAPS elorejelzesek (COB- es profilszures nelkul)', fontsize=12)
    right = left.twinx()
    x = plot_df['slot'] / 60
    if total_days == 1:
        spans = collect_non100_spans(devices, events, times, lo, hi)
        for idx, (a, b) in enumerate(spans):
            left.axvspan(a, b, color='lightgray', alpha=.35, zorder=0,
                         label='kizárva: profil ≠ 100%' if idx == 0 else '_nolegend_')
    else:
        valid_slots = set(avg['slot'].astype(int))
        low_slots = [s for s in range(START_HOUR * 60, END_HOUR * 60, SLOT_MINUTES) if s not in valid_slots]
        for idx, (a, b) in enumerate(slots_to_spans(low_slots, SLOT_MINUTES)):
            left.axvspan(a, b, color='lightgray', alpha=.25, zorder=0,
                         label=f'kizárva (< {min_days} nap)' if idx == 0 else '_nolegend_')
    right.bar(x, plot_df['DEV5'], width=SLOT_MINUTES / 60 * .82,
              color='#76ad93', edgecolor='#52695d', alpha=.65, label='DEV / 6', zorder=1)
    left.plot(x, plot_df['BG'], color='royalblue', lw=2.8, label='BG', zorder=3)
    left.plot(x, plot_df['IOB'], color='deeppink', lw=2.5, label='IOB', zorder=3)
    right.plot(x, plot_df['negative_bgi'], color='purple', lw=2.6, label='-BGI', zorder=4)
    left.axhline(0, color='gray', lw=.9, ls='--', alpha=.6, zorder=2)
    left.axhline(TARGET_MMOL, color='royalblue', lw=.9, ls='--', alpha=.35, zorder=2)
    left.axhline(4.0, color='crimson', lw=1, ls='--', alpha=.55, zorder=2)
    left.axhline(10.0, color='darkorange', lw=1, ls='--', alpha=.55, zorder=2)
    left.set_ylabel('BG (mmol/L) / IOB (E)')
    right.set_ylabel('DEV/6 és -BGI (mmol/L / 5 perc)')
    raw_lo = min(-.4, float(avg['IOB'].min()) - .3)
    raw_hi = max(8, float(avg['BG'].max()) + .5)
    bound_left = max(abs(raw_lo), abs(raw_hi))
    left.set_ylim(-bound_left, bound_left)
    bound = max(.1, float(avg[['DEV5', 'negative_bgi']].abs().max().max()) * 1.15)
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
        # A felso, szuretlen gorbe napjainak szama ugyanazon a panelen.
        # A kivalasztott adatok darabszamat napokra, nem rekordokra szamoljuk.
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
    left.legend(a + b, al + bl, loc='upper left', ncol=4, frameon=True, fontsize=8)
    agg_label = 'medián' if AGG_MODE == 'median' else 'átlag'
    filter_info = f', min. {min_days} nap/pont' if total_days > 1 else ''
    left.set_title(f'Tipikus profil ({agg_label}) | {START_DATE} - {END_DATE} | COB=0, profil 100%{filter_info}\n'
                   f'{len(df)} rekord, {total_days} nap, {len(avg)}/{len(avg_all)} ötperces pont', pad=12, fontsize=11)
    fig.subplots_adjust(top=.92, bottom=.10, hspace=.32)
    fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Mentve:', OUTPUT_PNG, OUTPUT_CSV, OUTPUT_AVG_CSV,
          OUTPUT_FORECAST_CSV, OUTPUT_FORECAST_AVG_CSV)

    # ÚJ: IOB komponensek külön CSV és grafikon, az eredeti főábrát nem érinti.
    iob_cols = ['IOB', 'IOB_loop_detail', 'IOB_basal', 'IOB_bolus_residual',
                'sensitivityRatio', 'IOB_payload_minus_detail']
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
            plot = insert_gap_breaks(show, ['IOB', 'IOB_basal', 'IOB_bolus_residual', 'sensitivityRatio'])
            xx = plot['slot'] / 60
            fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
            top.plot(xx, plot['IOB'], label='Loop IOB (E)', lw=2.3)
            top.plot(xx, plot['IOB_basal'], label='Bázis IOB (E)', lw=2)
            top.plot(xx, plot['IOB_bolus_residual'], label='Maradék: teljes − bázis (E)', lw=2)
            top.axhline(0, color='gray', ls='--', lw=.8)
            top.set_ylabel('IOB (E)')
            top.legend()
            top.grid(alpha=.2)
            bottom.plot(xx, plot['sensitivityRatio'], color='darkorange', label='sensitivityRatio')
            bottom.axhline(1, color='gray', ls='--', lw=.8)
            bottom.set_ylabel('sensitivityRatio')
            bottom.set_xlim(START_HOUR - .05, END_HOUR + .05)
            bottom.set_xticks(ticks)
            bottom.set_xticklabels(labels, rotation=45)
            bottom.grid(alpha=.2)
            bottom.legend()
            fig.suptitle(f'IOB-komponensek diagnosztika | {START_DATE} - {END_DATE}\n'
                         'Nem History Browser IOB-rekonstrukció')
            fig.tight_layout()
            fig.savefig(OUTPUT_IOB_PNG, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print('Mentve:', OUTPUT_IOB_CSV, OUTPUT_IOB_PNG)


if __name__ == '__main__':
    main()
