"""AAPS History IOB kutatasi rekonstrukcio (nem doziskalkulator).
A dev-bgi.py mellett futtasd: python a.py
Fuggesek: requests, pandas, matplotlib, numpy.
"""
import importlib.util
import json
import math
from bisect import bisect_right
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ------------------- BEALLITASOK -------------------
START_DATE = '2026.12.10'
END_DATE = '2026.12.10'
START_HOUR = 0
END_HOUR = 9
DIA_FALLBACK_HOURS = 9.0
PEAK_MINUTES = 55.0
LOOKBACK_HOURS = 12  # 9 ora DIA-nal elegendo, korabbi profilhoz is kellhet
PULSE_MINUTES = 5
# ---------------------------------------------------

base = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('nightscout_main', base / 'dev-bgi.py')
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)
TZ = ns.TZ


def num(v):
    return ns.numeric(v)


def event_ms(e):
    for k in ('date', 'mills'):
        v = num(e.get(k))
        if v is not None:
            return int(v)
    return ns.from_iso(e.get('created_at'))


def iob_fraction(age_min, dia_h, peak_min):
    """ICfg.iobCalcForTreatment bilinear exponential IOB (1 E beadott)."""
    td = max(300.0, dia_h * 60.0)
    tp = min(max(1.0, peak_min), td / 2 - 1.0)
    if age_min < 0 or age_min >= td:
        return 0.0
    tau = tp * (1.0 - tp / td) / (1.0 - 2.0 * tp / td)
    a = 2.0 * tau / td
    s = 1.0 / (1.0 - a + (1.0 + a) * math.exp(-td / tau))
    t = age_min
    value = 1.0 - s * (1.0 - a) * ((t*t / (tau*td*(1.0-a)) - t/tau - 1.0) * math.exp(-t/tau) + 1.0)
    return max(0.0, min(1.0, value))


def basal_at(schedule, timestamp):
    if not isinstance(schedule, list) or not schedule:
        return None
    local = datetime.fromtimestamp(timestamp / 1000, TZ)
    second = local.hour*3600 + local.minute*60 + local.second
    pairs = []
    for item in schedule:
        t = num(item.get('timeAsSeconds'))
        if t is None:
            try:
                hh, mm = map(int, item['time'].split(':')[:2])
                t = hh*3600 + mm*60
            except (KeyError, ValueError, TypeError):
                continue
        rate = num(item.get('value'))
        if rate is not None:
            pairs.append((t, rate))
    if not pairs:
        return None
    pairs.sort()
    valid = [r for t, r in pairs if t <= second]
    return valid[-1] if valid else pairs[-1][1]


def profile_data(switch, timestamp, profiles, profile_times):
    """A profilvaltas profileJson elso, majd a profil store nevenek megfelelo rekord.
    DIA-t a store-bol vesszuk, ha elerheto; profilbol kulon nem becsulunk PEAK-et.
    """
    obj = switch.get('profileJson')
    if isinstance(obj, str):
        try: obj = json.loads(obj)
        except ValueError: obj = None
    if not isinstance(obj, dict) or not obj.get('basal'):
        i = bisect_right(profile_times, timestamp) - 1
        if i >= 0:
            rec = profiles[i][1]
            store = rec.get('store') or {}
            name = switch.get('originalProfileName') or switch.get('profile') or rec.get('defaultProfile')
            obj = store.get(name)
            if obj is None:
                obj = store.get(rec.get('defaultProfile'))
    return obj if isinstance(obj, dict) else None


def main():
    start = ns.parse_day(START_DATE)
    end = ns.parse_day(END_DATE) + timedelta(days=1)
    lo, hi = ns.to_ms(start), ns.to_ms(end)
    history_start = start - timedelta(hours=LOOKBACK_HOURS)
    print('Adatok lekerese, a fo dev-bgi.py valtozatlan.')
    treatments = ns.fetch('treatments', ns.to_ms(history_start - timedelta(days=2)), hi)
    devices = ns.fetch('devicestatus', lo, hi)
    # A profile vegpont datum szerinti lapozasa a korabbi tapasztalat szerint nem megbizhato.
    # Itt kulon, kis listakent kerjuk le a profilt, majd a profileJson az elso forras.
    response = ns.session.get(ns.NS_URL.rstrip('/') + '/api/v1/profile.json',
                              params={'count': 1000}, timeout=90)
    response.raise_for_status()
    profile_records = response.json()
    if not isinstance(profile_records, list):
        raise ValueError('Profile endpoint nem listat adott vissza')
    profiles = sorted([(ns.from_iso(p.get('startDate')), p) for p in profile_records
                       if ns.from_iso(p.get('startDate')) is not None], key=lambda x: x[0])
    profile_times = [x[0] for x in profiles]
    # A teljes Profile Switch esemenyt taroljuk, nem a fo program
    # (timestamp, percentage, duration, name) tuple-jat.
    switches = sorted(
        [(event_ms(e), e) for e in treatments
         if e.get('eventType') == 'Profile Switch' and event_ms(e) is not None],
        key=lambda x: x[0]
    )
    switch_times = [x[0] for x in switches]
    temps = sorted([(event_ms(e), e) for e in treatments
                    if e.get('eventType') == 'Temp Basal' and event_ms(e) is not None], key=lambda x: x[0])
    temp_times = [x[0] for x in temps]
    print('Profil rekordok:', len(profiles), '| TBR esemenyek:', len(temps))

    # 5 perces TBR impulzusok a korabbi 9+ orabol.
    pulse_times = range(ns.to_ms(history_start), hi, PULSE_MINUTES*60000)
    pulses = []
    missing = 0
    for t in pulse_times:
        si = bisect_right(switch_times, t)-1
        if si < 0:
            missing += 1
            continue
        switch = switches[si][1]
        prof = profile_data(switch, t, profiles, profile_times)
        if prof is None:
            missing += 1
            continue
        basal = basal_at(prof.get('basal'), t)
        if basal is None:
            missing += 1
            continue
        dia = num(prof.get('dia')) or DIA_FALLBACK_HOURS
        ti = bisect_right(temp_times, t)-1
        if ti < 0:
            continue
        tt, tb = temps[ti]
        duration = num(tb.get('duration'))
        if duration is None or duration <= 0 or t >= tt + duration*60000:
            continue
        absolute = num(tb.get('absolute'))
        rate = num(tb.get('rate'))
        if absolute is not None:
            actual = absolute
        elif rate is not None and (tb.get('type') == 'PERCENT' or tb.get('isAbsolute') is False):
            actual = basal*rate/100
        elif rate is not None:
            actual = rate
        else:
            continue
        pulses.append((t, (actual-basal)*PULSE_MINUTES/60, dia))

    rows = []
    for d in devices:
        t = num(d.get('date'))
        if t is None or not lo <= t < hi:
            continue
        local = datetime.fromtimestamp(t/1000, TZ)
        if not START_HOUR <= local.hour < END_HOUR:
            continue
        oa = d.get('openaps') or {}
        iob = oa.get('iob') or {}
        loop_iob = num(iob.get('iob'))
        loop_basal = num(iob.get('basaliob'))
        if loop_iob is None or loop_basal is None:
            continue
        history_basal = sum(amount*iob_fraction((t-pt)/60000, dia, PEAK_MINUTES)
                            for pt, amount, dia in pulses if 0 <= t-pt < dia*3600000)
        # A bolus resz megegyezeset FELTETELEZZUK, nem bizonyitottuk.
        history_estimate = loop_iob - loop_basal + history_basal
        rows.append({'timestamp': local.isoformat(), 'loop_iob_E': loop_iob,
                     'loop_basal_E': loop_basal, 'history_basal_est_E': history_basal,
                     'history_total_est_E': history_estimate,
                     'history_minus_loop_E': history_estimate-loop_iob,
                     'bolus_residual_E': loop_iob-loop_basal})
    if not rows:
        print('Nincs szamithato rekord. Ellenorizd a datumot es a profilokat.')
        return
    df = pd.DataFrame(rows).sort_values('timestamp')
    df.to_csv('iob_history_becsles.csv', index=False, encoding='utf-8-sig')
    print('Szamithato rekordok:', len(df), '| TBR impulzusok:', len(pulses),
          '| profil nelkuli 5 perces lepesek:', missing)
    print('History - Loop becsult kulonbseg (E):')
    print(df.history_minus_loop_E.describe().to_string())
    fig, ax = plt.subplots(figsize=(13, 6))
    x = pd.to_datetime(df.timestamp)
    ax.plot(x, df.loop_iob_E, label='Loop IOB (NS)')
    ax.plot(x, df.history_total_est_E, label='History IOB becsles (nem validalt)')
    ax.plot(x, df.history_minus_loop_E, label='Becsult kulonbseg')
    ax.axhline(0, color='gray', lw=.8)
    ax.grid(alpha=.2)
    ax.set_ylabel('IOB (E)')
    ax.legend()
    ax.set_title('AAPS IOB rekonstrukcios proba | DIA profilbol, PEAK 55 perc')
    fig.tight_layout()
    fig.savefig('iob_history_becsles.png', dpi=180)
    plt.close(fig)
    print('Mentve: iob_history_becsles.csv, iob_history_becsles.png')
    print('FIGYELEM: TBR-pulzus kozelites, nem teljes AAPS History algoritmus.')


if __name__ == '__main__':
    main()
