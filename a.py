"""AAPS loop vs History bázisreferencia diagnosztika. Nem teljes IOB-rekonstrukció.
Telepítés: pip install requests pandas matplotlib
Futtatás: python iob_bazis_ellenorzes.py
"""
import json, os, math
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from bisect import bisect_right
import requests
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NS_URL = 'https://muranyimate.10be.de'
API_TOKEN = os.getenv('NS_API_TOKEN', '')
START_DATE = '2026.12.10'
END_DATE = '2026.12.10'
TIMEZONE = 'Europe/Budapest'
START_HOUR, END_HOUR = 0, 24
COUNT = 400
LOOKBACK_DAYS = 2
LOCAL_JSON = False  # True: a mappában levő treatments.json, devicestatus.json használata
TZ = ZoneInfo(TIMEZONE)
S = requests.Session()
if API_TOKEN: S.headers['Authorization'] = 'Bearer ' + API_TOKEN


def ms(dt): return int(dt.timestamp()*1000)
def utciso(t): return datetime.fromtimestamp(t/1000,timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z')
def iso_ms(v):
    try: return ms(datetime.fromisoformat(str(v).replace('Z','+00:00')))
    except (ValueError,TypeError): return None

def fetch_day(endpoint, begin, end):
    url=NS_URL.rstrip('/')+'/api/v1/'+endpoint+'.json'
    out=[]; seen=set(); upper=ms(end); lower=ms(begin)
    while upper>lower:
        r=S.get(url,params={'find[created_at][$gte]':utciso(lower),
                            'find[created_at][$lt]':utciso(upper),
                            'sort[created_at]':-1,'count':COUNT},timeout=90)
        r.raise_for_status(); batch=r.json()
        if not isinstance(batch,list): raise ValueError('Nem JSON lista: '+endpoint)
        if not batch: break
        stamps=[]
        for obj in batch:
            t=iso_ms(obj.get('created_at'))
            if t is None or not lower<=t<upper: continue
            stamps.append(t)
            ident=str(obj.get('_id') or obj.get('identifier') or (t,repr(obj)))
            if ident not in seen: seen.add(ident);out.append(obj)
        if not stamps: raise RuntimeError('Nem halad a lekérdezés: '+endpoint)
        upper=min(stamps)
        # Nincs len(batch) szerinti korai leállás.
    return out

def fetch(endpoint,begin,end):
    result=[]; day=begin.replace(hour=0,minute=0,second=0,microsecond=0)
    while day<end:
        a=max(day,begin); b=min(day+timedelta(days=1),end)
        part=fetch_day(endpoint,a,b)
        print(endpoint,day.date(),len(part))
        result.extend(part);day+=timedelta(days=1)
    return result

def n(v):
    try: return float(str(v).replace(',','.'))
    except (TypeError,ValueError): return None

def event_ms(e):
    v=n(e.get('date')) or n(e.get('mills'))
    return int(v) if v is not None else iso_ms(e.get('created_at'))

def basal_from_profile_json(s,at):
    try: p=json.loads(s) if isinstance(s,str) else s
    except (ValueError,TypeError): return None
    if not isinstance(p,dict): return None
    schedule=p.get('basal') or []
    if not schedule: return None
    local=datetime.fromtimestamp(at/1000,TZ)
    sec=local.hour*3600+local.minute*60+local.second
    choices=[]
    for row in schedule:
        start=n(row.get('timeAsSeconds'))
        if start is None:
            try:
                hh,mm=map(int,row['time'].split(':')[:2]);start=hh*3600+mm*60
            except (KeyError,ValueError): continue
        value=n(row.get('value'))
        if value is not None: choices.append((start,value))
    if not choices:return None
    choices.sort()
    eligible=[v for t,v in choices if t<=sec]
    return eligible[-1] if eligible else choices[-1][1]

def main():
    start=datetime.strptime(START_DATE,'%Y.%m.%d').replace(tzinfo=TZ)
    end=datetime.strptime(END_DATE,'%Y.%m.%d').replace(tzinfo=TZ)+timedelta(days=1)
    history=start-timedelta(days=LOOKBACK_DAYS)
    if LOCAL_JSON:
        treatments=json.load(open('treatments.json',encoding='utf-8'))
        devices=json.load(open('devicestatus.json',encoding='utf-8'))
    else:
        treatments=fetch('treatments',history,end)
        devices=fetch('devicestatus',start,end)
    switches=sorted([(event_ms(e),e) for e in treatments if e.get('eventType')=='Profile Switch' and event_ms(e) is not None],key=lambda x:x[0])
    sw_times=[x[0] for x in switches]
    # A temp basal megszakítások/átfedések esetén az utolsó érvényes eseményt használjuk.
    temps=sorted([(event_ms(e),e) for e in treatments if e.get('eventType')=='Temp Basal' and event_ms(e) is not None],key=lambda x:x[0])
    tb_times=[x[0] for x in temps]
    rows=[]
    for d in devices:
        t=n(d.get('date'))
        if t is None or not ms(start)<=t<ms(end):continue
        stamp=datetime.fromtimestamp(t/1000,TZ)
        if not START_HOUR<=stamp.hour<END_HOUR:continue
        oa=d.get('openaps') or {}; iob=oa.get('iob') or {}
        payload=oa.get('suggested') or oa.get('enacted') or {}
        loop=n(iob.get('iob')); basal_iob=n(iob.get('basaliob'))
        ratio=n(payload.get('sensitivityRatio'))
        si=bisect_right(sw_times,t)-1
        if si<0:continue
        sw=switches[si][1]
        # A profileJson tartalmazhat már skálázott profilt; ezt a CSV-ben külön jelöljük.
        basal=basal_from_profile_json(sw.get('profileJson'),t)
        if basal is None:continue
        ti=bisect_right(tb_times,t)-1
        temp=None
        if ti>=0:
            tt,e=temps[ti]; dur=n(e.get('duration'))
            if dur is not None and dur>0 and t<tt+dur*60000:temp=e
        if temp is None or ratio is None:continue
        absolute=n(temp.get('absolute'))
        rate=n(temp.get('rate'))
        if absolute is not None:
            actual=absolute;kind='absolute'
        elif rate is not None and (temp.get('type')=='PERCENT' or temp.get('isAbsolute') is False):
            actual=basal*rate/100;kind='percent'
        elif rate is not None:
            actual=rate;kind='rate_assumed_absolute'
        else:continue
        history_net=actual-basal
        loop_net=actual-basal*ratio
        rows.append({'timestamp':stamp.isoformat(),'loop_iob':loop,'loop_basaliob':basal_iob,
                     'sensitivityRatio':ratio,'profile_basal_Eh':basal,'temp_basal_Eh':actual,
                     'history_net_Eh':history_net,'loop_net_Eh':loop_net,
                     'net_difference_Eh':history_net-loop_net,
                     'theoretical_difference_Eh':basal*(ratio-1),
                     'profile_name':sw.get('profile'),'profile_pct':sw.get('percentage'),
                     'temp_kind':kind})
    if not rows:
        print('Nincs összevethető rekord. Ellenőrizd a dátumot és a profileJson / Temp Basal mezőket.')
        return
    df=pd.DataFrame(rows).sort_values('timestamp')
    df.to_csv('iob_bazis_diagnosztika.csv',index=False,encoding='utf-8-sig')
    print('\nÖsszevethető rekordok:',len(df))
    print('Nettó bázisráta különbség (E/óra):',df.net_difference_Eh.describe().to_string())
    print('Ellenőrzés max abs eltérés:',(df.net_difference_Eh-df.theoretical_difference_Eh).abs().max())
    print('FIGYELEM: ez E/óra eltérés, NEM IOB E-ben. Az IOB-hoz az inzulinhatás-görbe és teljes TBR előzmény kell.')
    x=pd.to_datetime(df.timestamp)
    fig,axs=plt.subplots(2,1,figsize=(12,8),sharex=True)
    axs[0].plot(x,df.history_net_Eh,label='History referencia, nettó TBR (E/óra)')
    axs[0].plot(x,df.loop_net_Eh,label='Loop referencia, nettó TBR (E/óra)')
    axs[0].legend();axs[0].grid(alpha=.2)
    axs[1].plot(x,df.net_difference_Eh,label='Referencia-különbség (E/óra)')
    axs[1].plot(x,df.sensitivityRatio,label='sensitivityRatio (dimenzió nélküli)',alpha=.6)
    axs[1].legend();axs[1].grid(alpha=.2)
    fig.suptitle('IOB eltérés: bázisreferencia diagnosztika (nem teljes IOB rekonstrukció)')
    fig.tight_layout();fig.savefig('iob_bazis_diagnosztika.png',dpi=180);plt.close(fig)
    print('Mentve: iob_bazis_diagnosztika.csv, iob_bazis_diagnosztika.png')

if __name__=='__main__':main()
