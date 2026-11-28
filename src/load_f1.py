"""Download raw FastF1 position samples (no merged/interpolated telemetry) for pole laps."""
import sys, json, numpy as np, fastf1, logging
fastf1.set_log_level(logging.WARNING)
fastf1.Cache.enable_cache(sys.argv[1] if len(sys.argv) > 1 else 'cache_f1')
EVENTS = [(2023, 'Monza'), (2023, 'Monaco'), (2023, 'Silverstone'), (2023, 'Suzuka'), (2023, 'Spa')]
for year, gp in EVENTS:
    s = fastf1.get_session(year, gp, 'Q'); s.load(laps=True, telemetry=True, weather=False, messages=False)
    lap = s.laps.pick_fastest()
    pos = lap.get_pos_data()          # raw position stream, sliced to lap (edges not interpolated)
    car = lap.get_car_data()          # raw car stream (Speed channel), independent of positions
    src = pos['Source'].value_counts().to_dict()
    t = pos['SessionTime'].dt.total_seconds().to_numpy()
    tc = car['SessionTime'].dt.total_seconds().to_numpy()
    out = dict(t=t, x=pos['X'].to_numpy()/10, y=pos['Y'].to_numpy()/10, z=pos['Z'].to_numpy()/10,
               status=(pos['Status'] == 'OnTrack').to_numpy(), tc=tc, speed=car['Speed'].to_numpy()/3.6,
               brake=car['Brake'].to_numpy().astype(float), throttle=car['Throttle'].to_numpy())
    lat, lon = s.session_info['Meeting']['Circuit'].get('Latitude', None), None
    np.savez(f'data/raw_{gp.lower()}.npz', **out, driver=lap['Driver'], laptime=lap['LapTime'].total_seconds())
    dt = np.diff(t)
    print(f"{gp:12s} {lap['Driver']} lap={lap['LapTime'].total_seconds():.3f}s Npos={len(t)} Ncar={len(tc)} "
          f"pos dt median={np.median(dt):.3f} min={dt.min():.3f} max={dt.max():.3f} src={src}")
