"""AAPS History IOB kutatasi becsles, pontosabb TBR-idokezelessel.
Futtatas: python a.py (a dev-bgi.py melletti mappaban).
Nem orvosi adagolasi eszkoz; a History IOB meg nem validalt.
"""
import importlib.util
import json
import math
from bisect import bisect_right
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -------------------- BEALLITASOK --------------------
START_DATE = '2026.12.10'
END_DATE = '2026.12.10'
START_HOUR = 0
END_HOUR = 9
PEAK_MINUTES = 55.0
DIA_FALLBACK_HOURS = 9.0
LOOKBACK_HOURS = 12
STEP_MINUTES = 5
# ----------------------------------------------------

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('nightscout_main', ROOT / 'dev-bgi.py')
if spec is None or spec.loader is None:
    raise RuntimeError('A dev-bgi.py nem talalhato az a.py mellett.')
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)
TZ = ns.TZ


def number(x):
    return ns.numeric(x)


def event_time(e):
    for field in ('date', 'mills'):
        val = number(e.get(field))
        if val is not None:
            return int(val)
    return ns.from_iso(e.get('created_at'))


def iob_fraction(age, dia_hours, peak):
    """ICfg exponencialis IOB-maradek 1 E bolusra (kutatasi atultetes)."""
    td = max(300.0, 60.0 * dia_hours)
    tp = min(max(1.0, peak), td / 2.0 - 1.0)
    if age < 0 or age >= td:
        return 0.0
    tau = tp * (1.0 - tp / td) / (1.0 - 2.0 * tp / td)
    a = 2.0 * tau / td
    s = 1.0 / (1.0 - a + (1.0 + a) * math.exp(-td / tau))
    t = age
    value = 1.0 - s * (1.0 - a) * (
        (t*t / (tau*td*(1.0-a)) - t/tau - 1.0) * math.exp(-t/tau) + 1.0
    )
    return max(0.0, min(1.0, value))


def basal_at(schedule, timestamp):
    if not isinstance(schedule, list) or not schedule:
        return None
    dt = datetime.fromtimestamp(timestamp / 1000.0, TZ)
    sec = dt.hour * 3600 + dt.minute * 60 + dt.second
    pairs = []
    for item in schedule:
        t = number(item.get('timeAsSeconds'))
        if t is None:
            try:
                h, m = map(int, item['time'].split(':')[:2])
                t = h * 3600 + m * 60
            except (KeyError, ValueError, TypeError):
                continue
        rate = number(item.get('value'))
        if rate is not None:
            pairs.append((t, rate))
    if not pairs:
        return None
    pairs.sort()
    eligible = [rate for t, rate in pairs if t <= sec]
    return eligible[-1] if eligible else pairs[-1][1]


def profile_for(t, switches, switch_times, profiles, profile_times):
    si = bisect_right(switch_times, t) - 1
    if si < 0:
        return None, None
    switch = switches[si][1]
    obj = switch.get('profileJson')
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except ValueError:
            obj = None
    if not isinstance(obj, dict) or not obj.get('basal'):
        pi = bisect_right(profile_times, t) - 1
        if pi >= 0:
            record = profiles[pi][1]
            store = record.get('store') or {}
            name = switch.get('originalProfileName') or switch.get('profile') or record.get('defaultProfile')
            obj = store.get(name) or store.get(record.get('defaultProfile'))
    return (obj if isinstance(obj, dict) else None), switch


def actual_rate(e, basal):
    absolute = number(e.get('absolute'))
    if absolute is not None:
        return absolute
    rate = number(e.get('rate'))
    if rate is None:
        return None
    if e.get('type') == 'PERCENT' or e.get('isAbsolute') is False:
        return basal * rate / 100.0
    return rate


def make_intervals(temps):
    """Uj TBR az elozo TBR-t megszakitja. Az esemeny idopontja ms."""
    intervals = []
    for i, (start, event) in enumerate(temps):
        duration = number(event.get('duration'))
        if duration is None or duration <= 0:
            continue
        end = start + int(duration * 60000)
        if i + 1 < len(temps):
            end = min(end, temps[i+1][0])
        if end > start:
            intervals.append((start, end, event))
    return intervals


def main():
    start = ns.parse_day(START_DATE)
    end = ns.parse_day(END_DATE) + timedelta(days=1)
    lo, hi = ns.to_ms(start), ns.to_ms(end)
    lookback = start - timedelta(hours=LOOKBACK_HOURS)
    print('IOB ellenorzes: a dev-bgi.py nem modosul.')
    treatments = ns.fetch('treatments', ns.to_ms(lookback - timedelta(days=2)), hi)
    devices = ns.fetch('devicestatus', lo, hi)
    response = ns.session.get(ns.NS_URL.rstrip('/') + '/api/v1/profile.json',
                              params={'count': 1000}, timeout=90)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list):
        raise ValueError('Hibas profile.json valasz')
    profiles = sorted([(ns.from_iso(p.get('startDate')), p) for p in data
                       if ns.from_iso(p.get('startDate')) is not None], key=lambda x: x[0])
    profile_times = [x[0] for x in profiles]
    switches = sorted([(event_time(e), e) for e in treatments
                       if e.get('eventType') == 'Profile Switch' and event_time(e) is not None],
                      key=lambda x: x[0])
    switch_times = [x[0] for x in switches]
    temps = sorted([(event_time(e), e) for e in treatments
                    if e.get('eventType') == 'Temp Basal' and event_time(e) is not None],
                   key=lambda x: x[0])
    intervals = make_intervals(temps)
    print('TBR esemenyek:', len(temps), '| aktiv intervallumok:', len(intervals))

    # Az intervallumok tenyleges hatarairol indulunk, nem egesz orara kerekitenk.
    # 5 perces reszletek a kezdo idoponthoz kepest, az utolso rovidebb lehet.
    pulses = []
    missing = 0
    for begin, finish, event in intervals:
        if finish <= ns.to_ms(lookback) or begin >= hi:
            continue
        t = max(begin, ns.to_ms(lookback))
        finish = min(finish, hi)
        while t < finish:
            pulse_end = min(t + STEP_MINUTES * 60000, finish)
            middle = (t + pulse_end) / 2.0
            profile, switch = profile_for(middle, switches, switch_times, profiles, profile_times)
            basal = basal_at(profile.get('basal'), middle) if profile else None
            if basal is None:
                missing += 1
                t = pulse_end
                continue
            rate = actual_rate(event, basal)
            if rate is None:
                t = pulse_end
                continue
            dia = number(profile.get('dia')) or DIA_FALLBACK_HOURS
            amount = (rate - basal) * (pulse_end - t) / 3600000.0
            pulses.append({'time_ms': middle, 'amount_E': amount, 'dia_h': dia,
                           'tbr_start': begin, 'tbr_end': finish,
                           'basal_Eh': basal, 'actual_Eh': rate})
            t = pulse_end

    # Egy reprezentativ rekord minden helyi 5 perces idosavban.
    # A legkesobbi, ervenyes IOB-ot tartalmazo rekordot valasztjuk.
    by_slot = {}
    raw_valid = 0
    for d in devices:
        t = number(d.get('date'))
        if t is None or not lo <= t < hi:
            continue
        local = datetime.fromtimestamp(t / 1000, TZ)
        if not START_HOUR <= local.hour < END_HOUR:
            continue
        iob_data = (d.get('openaps') or {}).get('iob') or {}
        if number(iob_data.get('iob')) is None or number(iob_data.get('basaliob')) is None:
            continue
        raw_valid += 1
        slot = (local.date().isoformat(), local.hour * 60 + local.minute // STEP_MINUTES * STEP_MINUTES)
        if slot not in by_slot or t > number(by_slot[slot].get('date')):
            by_slot[slot] = d
    selected_devices = sorted(by_slot.values(), key=lambda d: number(d.get('date')))
    print('Ervenyes IOB rekordok:', raw_valid,
          '| egyedi 5 perces idosavok:', len(selected_devices),
          '| osszevont tobbletrekordok:', raw_valid - len(selected_devices))

    rows = []
    contributions = []
    for d in selected_devices:
        t = number(d.get('date'))
        if t is None or not lo <= t < hi:
            continue
        local = datetime.fromtimestamp(t / 1000, TZ)
        if not START_HOUR <= local.hour < END_HOUR:
            continue
        iob_data = (d.get('openaps') or {}).get('iob') or {}
        loop = number(iob_data.get('iob'))
        loop_basal = number(iob_data.get('basaliob'))
        if loop is None or loop_basal is None:
            continue
        history_basal = 0.0
        for p in pulses:
            age = (t - p['time_ms']) / 60000.0
            if age < 0 or age >= p['dia_h'] * 60:
                continue
            contrib = p['amount_E'] * iob_fraction(age, p['dia_h'], PEAK_MINUTES)
            history_basal += contrib
            if abs(contrib) >= 0.0001:
                contributions.append({'timestamp': local.isoformat(),
                                      'tbr_start': datetime.fromtimestamp(p['tbr_start']/1000, TZ).isoformat(),
                                      'pulse_time': datetime.fromtimestamp(p['time_ms']/1000, TZ).isoformat(),
                                      'pulse_amount_E': p['amount_E'],
                                      'history_iob_contribution_E': contrib,
                                      'basal_Eh': p['basal_Eh'], 'actual_Eh': p['actual_Eh']})
        estimate = loop - loop_basal + history_basal
        rows.append({'timestamp': local.isoformat(), 'loop_iob_E': loop,
                     'loop_basal_E': loop_basal, 'history_basal_est_E': history_basal,
                     'history_total_est_E': estimate,
                     'history_minus_loop_E': estimate-loop,
                     'bolus_residual_E': loop-loop_basal})

    if not rows:
        print('Nincs osszehasonlithato IOB rekord.')
        return
    df = pd.DataFrame(rows).sort_values('timestamp')
    df.to_csv('iob_history_becsles.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(contributions, columns=['timestamp', 'tbr_start', 'pulse_time',
                 'pulse_amount_E', 'history_iob_contribution_E', 'basal_Eh', 'actual_Eh']).to_csv(
                     'iob_tbr_hozzajarulasok.csv', index=False, encoding='utf-8-sig')
    print('Szamithato rekordok:', len(df), '| TBR impulzusok:', len(pulses),
          '| profil nelkuli lepesek:', missing)
    print('History - Loop becsult kulonbseg (E):')
    print(df['history_minus_loop_E'].describe().to_string())
    # Celozott 05:25-os ellenorzes: egyetlen idopont TBR-hozzajarulasai.
    if contributions:
        contrib_df = pd.DataFrame(contributions)
        stamps = pd.to_datetime(contrib_df['timestamp'])
        focus = contrib_df[(stamps.dt.hour == 5) & (stamps.dt.minute == 25)]
        if not focus.empty:
            print('\n05:25 TBR-hozzajarulasok (egyetlen reprezentativ rekord):')
            print(focus.groupby('tbr_start')['history_iob_contribution_E']
                  .sum().sort_values(ascending=False).head(10).to_string())
            print('05:25 osszes hozzajarulas (E):',
                  round(float(focus['history_iob_contribution_E'].sum()), 5))

    fig, ax = plt.subplots(figsize=(13, 6))
    x = pd.to_datetime(df['timestamp'])
    ax.plot(x, df['loop_iob_E'], label='Loop IOB (NS)')
    ax.plot(x, df['history_total_est_E'], label='History IOB becsles')
    ax.plot(x, df['history_minus_loop_E'], label='Becsult kulonbseg')
    ax.axhline(0, color='gray', linewidth=.8)
    ax.set_ylabel('IOB (E)')
    ax.grid(alpha=.2)
    ax.legend()
    ax.set_title('AAPS History IOB: TBR idointervallum-alapu becsles (nem validalt)')
    fig.tight_layout()
    fig.savefig('iob_history_becsles.png', dpi=180)
    plt.close(fig)
    print('Mentve: iob_history_becsles.csv, iob_history_becsles.png, iob_tbr_hozzajarulasok.csv')
    print('Figyelem: a modell nem teljes AAPS History implementacio.')


if __name__ == '__main__':
    main()
