"""Fetch raw F1 live-timing position samples for the pole lap of several 2023 qualifying sessions.

FastF1 >= 3.8 requires an F1TV login to access livetiming.formula1.com; OpenF1 (api.openf1.org)
re-publishes the *same* Position.z stream (x, y, z in the same 1/10 m units)
and the CarData.z stream (speed, brake). No interpolation is applied here: we store raw samples only.
"""
import json, sys, time, urllib.parse
import requests
import numpy as np
from datetime import datetime, timedelta

API = 'https://api.openf1.org/v1/'
def get(ep, **q):
    qs = '&'.join(f'{k}{"" if k[-1] in "<>" else "="}{urllib.parse.quote(str(v))}' for k, v in q.items())
    for attempt in range(5):
        try:
            r = requests.get(API + ep + '?' + qs, headers={'User-Agent': 'research-client'}, timeout=60)
            r.raise_for_status(); return r.json()
        except Exception as e:
            time.sleep(2 + 3 * attempt); err = e
    raise err
def iso(s): return datetime.fromisoformat(s.replace('Z', '+00:00'))

REF = '--ref' in sys.argv  # fastest lap of a DIFFERENT driver -> independent track map / lap prior
CIRCUITS = [a for a in sys.argv[1:] if a != '--ref'] or ['Monza', 'Monte Carlo', 'Spa-Francorchamps', 'Singapore', 'Silverstone', 'Suzuka']
sessions = get('sessions', year=2023, session_name='Qualifying')
for name in CIRCUITS:
    s = [x for x in sessions if x['circuit_short_name'] == name and not x.get('is_cancelled')][0]
    laps = [l for l in get('laps', session_key=s['session_key']) if l.get('lap_duration') and l.get('date_start')]
    lap = min(laps, key=lambda l: l['lap_duration'])
    if REF:
        lap = min([l for l in laps if l['driver_number'] != lap['driver_number']], key=lambda l: l['lap_duration'])
    t0 = iso(lap['date_start']); T = lap['lap_duration']
    lo, hi = (t0 - timedelta(seconds=3)).isoformat(), (t0 + timedelta(seconds=T + 3)).isoformat()
    loc = get('location', session_key=s['session_key'], driver_number=lap['driver_number'], **{'date>': lo, 'date<': hi})
    car = get('car_data', session_key=s['session_key'], driver_number=lap['driver_number'], **{'date>': lo, 'date<': hi})
    tp = np.array([(iso(p['date']) - t0).total_seconds() for p in loc])
    tc = np.array([(iso(p['date']) - t0).total_seconds() for p in car])
    np.savez(f'data/raw_{name.split("-")[0].replace(" ","").lower()}{"_ref" if REF else ""}.npz', t=tp,
             x=np.array([p['x'] for p in loc], float), y=np.array([p['y'] for p in loc], float),
             z=np.array([p['z'] for p in loc], float), tc=tc,
             speed=np.array([p['speed'] for p in car], float) / 3.6, brake=np.array([p['brake'] for p in car], float),
             throttle=np.array([p['throttle'] for p in car], float), laptime=T, driver=lap['driver_number'],
             session_key=s['session_key'], circuit=name, date_start=lap['date_start'])
    dt = np.diff(tp)
    print(f"{name:18s} drv#{lap['driver_number']:>2} lap={T:.3f}s Npos={len(tp)} Ncar={len(tc)} "
          f"dt med={np.median(dt):.3f} min={dt.min():.3f} max={dt.max():.3f} x-range={np.ptp([p['x'] for p in loc]):.0f}")
